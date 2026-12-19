#!/usr/bin/env python3
"""Train FOMOFaceNet (96x96x1 -> 12x12x2) on collected OpenMV captures and export int8 .tflite v3.

Uses strong spatial, photometric, and occlusion augmentations so the compact
~18K-param network generalizes across:
  - all 12x12 grid positions & distances (40 cm .. 2.2 m),
  - head yaw (+-40 deg), pitch down, and partial occlusions,
  - low-light ISO noise and empty-room hard negatives.

Usage
-----
  venv/bin/python training/train_fomo.py --epochs 45
  venv/bin/python training/train_fomo.py --epochs 50 --deploy
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.export_tflite_v3 import export_fomo_to_tflite_int8  # noqa: E402
from training.fomo_model import FOMOFaceNet  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "training" / "dataset"
DEFAULT_OUTPUT_TFLITE = PROJECT_ROOT / "models" / "fomo_face_int8.tflite"
DEFAULT_OUTPUT_PT = PROJECT_ROOT / "models" / "fomo_face.pt"


def _load_records(dataset_dir: Path) -> List[dict]:
    ann_path = dataset_dir / "annotations.jsonl"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotations not found: {ann_path}")
    recs: List[dict] = []
    for ln in ann_path.read_text().splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        img_p = dataset_dir / rec["file"]
        if img_p.exists():
            rec["abs_path"] = str(img_p)
            recs.append(rec)
    return recs


def _stratified_split(records: List[dict], val_frac: float = 0.18, seed: int = 42) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    by_phase: Dict[str, List[dict]] = {}
    for r in records:
        by_phase.setdefault(r.get("phase", "other"), []).append(r)
    train_recs: List[dict] = []
    val_recs: List[dict] = []
    for phase, items in sorted(by_phase.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) >= 4 else 0
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])
    return train_recs, val_recs


def _build_fomo_target(
    faces: List[Tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    grid: int = 12,
) -> np.ndarray:
    """Build (12, 12) int64 class target map (0=background, 1=face centroid)."""
    target = np.zeros((grid, grid), dtype=np.int64)
    for (cx, cy, bw, bh) in faces:
        if not (0.0 <= cx < img_w and 0.0 <= cy < img_h):
            continue
        gx = min(grid - 1, max(0, int((cx / img_w) * grid)))
        gy = min(grid - 1, max(0, int((cy / img_h) * grid)))
        target[gy, gx] = 1
        # Mark immediate 4-neighbors only for large close faces (> 20% of width)
        if bw > img_w * 0.20:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < grid and 0 <= ny < grid:
                    target[ny, nx] = 1
    return target


def _augment_sample(
    gray: np.ndarray,
    faces: List[Tuple[float, float, float, float]],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
    h, w = gray.shape[:2]
    out_img = gray.copy()
    out_faces = list(faces)

    # 1. Random horizontal flip
    if rng.random() < 0.5:
        out_img = cv2.flip(out_img, 1)
        out_faces = [(w - 1.0 - cx, cy, bw, bh) for (cx, cy, bw, bh) in out_faces]

    # 2. Random affine: scale (0.55..1.25 -> teaches far & close scales!), shift (+-28%), rotation (+-14 deg)
    scale = float(rng.uniform(0.55, 1.25))
    angle = float(rng.uniform(-14.0, 14.0))
    tx = float(rng.uniform(-0.26, 0.26) * w)
    ty = float(rng.uniform(-0.22, 0.22) * h)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    border_val = int(np.median(out_img))
    out_img = cv2.warpAffine(out_img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_val)

    new_faces: List[Tuple[float, float, float, float]] = []
    for (cx, cy, bw, bh) in out_faces:
        nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        nbw = bw * scale
        nbh = bh * scale
        # Keep face if centroid stays cleanly inside frame and >= 10 px
        if 4.0 <= nx < (w - 4.0) and 4.0 <= ny < (h - 4.0) and nbw >= 10.0 and nbh >= 10.0:
            new_faces.append((float(nx), float(ny), float(nbw), float(nbh)))
    out_faces = new_faces

    # 3. Random brightness/contrast + ISO noise
    alpha = float(rng.uniform(0.75, 1.28))
    beta = float(rng.uniform(-24.0, 24.0))
    arr = np.clip(out_img.astype(np.float32) * alpha + beta, 0.0, 255.0)
    if rng.random() < 0.65:
        sigma = float(rng.uniform(2.0, 12.0))
        arr = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 255.0)
    out_img = arr.astype(np.uint8)

    # 4. Synthetic Hard-Negative Mining (20% of positive frames -> erase face region so
    # the network learns that torso/hoodie/wall/lamp/door without a face = 0.0!)
    if len(out_faces) > 0 and rng.random() < 0.22:
        bg_fill = int(np.median(out_img))
        for (cx, cy, bw, bh) in out_faces:
            x0 = max(0, int(cx - bw * 0.75))
            y0 = max(0, int(cy - bh * 0.75))
            x1 = min(w, int(cx + bw * 0.75))
            y1 = min(h, int(cy + bh * 0.75))
            patch = rng.normal(bg_fill, 10.0, size=(max(1, y1 - y0), max(1, x1 - x0)))
            out_img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)
        out_faces = []
    elif rng.random() < 0.30:
        # Random cutout (teaches occlusion robustness)
        cw = int(rng.integers(14, 48))
        ch = int(rng.integers(14, 42))
        cx0 = int(rng.integers(0, max(1, w - cw)))
        cy0 = int(rng.integers(0, max(1, h - ch)))
        out_img[cy0 : cy0 + ch, cx0 : cx0 + cw] = int(rng.integers(20, 235))

    return out_img, out_faces


class FOMOFaceDataset(Dataset):
    def __init__(self, records: List[dict], augment: bool = False, repeats: int = 1, seed: int = 42):
        self.augment = augment
        self.repeats = max(1, repeats)
        self.rng = np.random.default_rng(seed)
        self.samples: List[Tuple[np.ndarray, List[Tuple[float, float, float, float]], str]] = []
        for r in records:
            gray = cv2.imread(r["abs_path"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            faces = [(float(f["cx"]), float(f["cy"]), float(f["w"]), float(f["h"])) for f in r.get("faces", [])]
            self.samples.append((gray, faces, r.get("phase", "other")))

    def __len__(self) -> int:
        return len(self.samples) * self.repeats

    def __getitem__(self, idx: int):
        gray, faces, phase = self.samples[idx % len(self.samples)]
        if self.augment:
            gray, faces = _augment_sample(gray, faces, self.rng)
        h, w = gray.shape[:2]
        resized = cv2.resize(gray, (FOMOFaceNet.INPUT_SIZE, FOMOFaceNet.INPUT_SIZE), interpolation=cv2.INTER_AREA)
        x = (resized.astype(np.float32) / 255.0)[None, :, :]
        y = _build_fomo_target(faces, w, h, grid=FOMOFaceNet.GRID_SIZE)
        has_face = 1 if len(faces) > 0 else 0
        return torch.from_numpy(x), torch.from_numpy(y), has_face, phase


@torch.no_grad()
def evaluate_model(model: FOMOFaceNet, loader: DataLoader, prob_thresh: float = 0.55) -> Dict[str, object]:
    model.eval()
    pos_tot = pos_hit = neg_tot = neg_fp = 0
    by_phase: Dict[str, List[int]] = {}  # phase -> [hits, total]

    for x, y, has_face, phases in loader:
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]  # (B, 12, 12)
        for i in range(x.shape[0]):
            p_map = probs[i].numpy()
            t_map = y[i].numpy()
            ph = str(phases[i])
            by_phase.setdefault(ph, [0, 0])
            by_phase[ph][1] += 1

            pred_pos = float(p_map.max()) >= prob_thresh
            if int(has_face[i]) == 1:
                pos_tot += 1
                # Localized hit: max prob cell within Chebyshev distance <= 1 of a GT centroid cell
                py, px = np.unravel_index(int(np.argmax(p_map)), p_map.shape)
                gt_ys, gt_xs = np.where(t_map == 1)
                dist = np.min(np.maximum(np.abs(gt_ys - py), np.abs(gt_xs - px))) if len(gt_ys) > 0 else 99
                if pred_pos and dist <= 1:
                    pos_hit += 1
                    by_phase[ph][0] += 1
            else:
                neg_tot += 1
                if pred_pos:
                    neg_fp += 1
                else:
                    by_phase[ph][0] += 1

    recall = pos_hit / max(1, pos_tot)
    fpr = neg_fp / max(1, neg_tot)
    phase_acc = {k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_phase.items())}
    return {
        "val_recall": round(recall, 4),
        "val_fpr": round(fpr, 4),
        "val_pos": f"{pos_hit}/{pos_tot}",
        "val_neg_fp": f"{neg_fp}/{neg_tot}",
        "by_phase": phase_acc,
    }


def train_fomo(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    face_weight: float = 10.0,
    output_tflite: Path = DEFAULT_OUTPUT_TFLITE,
    output_pt: Path = DEFAULT_OUTPUT_PT,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    records = _load_records(dataset_dir)
    train_recs, val_recs = _stratified_split(records, val_frac=0.18, seed=seed)
    print(f"[train] Loaded {len(records)} samples -> train={len(train_recs)}, val={len(val_recs)}")

    train_ds = FOMOFaceDataset(train_recs, augment=True, repeats=6, seed=seed)
    val_ds = FOMOFaceDataset(val_recs, augment=False, repeats=1, seed=seed + 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = FOMOFaceNet(width_mult=1.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] FOMOFaceNet params: {n_params:,}")

    weights = torch.tensor([1.0, float(face_weight)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_score = -1.0
    best_state = None
    best_metrics: Dict[str, object] = {}
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for x, y, _, _ in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            m = evaluate_model(model, val_loader, prob_thresh=0.68)
            score = float(m["val_recall"]) - 1.5 * float(m["val_fpr"])
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = m
            print(
                f"[ep {ep:02d}/{epochs}] loss={loss_sum/max(1,n_batches):.4f} "
                f"val_recall={m['val_recall']*100:.1f}% ({m['val_pos']}) "
                f"val_fpr={m['val_fpr']*100:.1f}% ({m['val_neg_fp']}) "
                f"by_phase={m['by_phase']}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_pt)

    # Calibration set for int8 activation range estimation (up to 96 real samples)
    calib_ds = FOMOFaceDataset(records, augment=False, repeats=1, seed=seed)
    calib_imgs = np.stack([calib_ds[i][0].numpy() for i in range(min(96, len(calib_ds)))], axis=0)
    tflite_path = export_fomo_to_tflite_int8(model, calib_imgs, output_tflite)

    elapsed = round(time.monotonic() - t0, 1)
    summary = {
        "epochs": epochs,
        "elapsed_s": elapsed,
        "params": n_params,
        "tflite_path": str(tflite_path),
        "tflite_bytes": tflite_path.stat().st_size,
        "best_val": best_metrics,
    }
    print(f"[train] Done in {elapsed}s -> {tflite_path} ({tflite_path.stat().st_size} bytes)")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--face-weight", type=float, default=6.0)
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_TFLITE))
    ap.add_argument("--deploy", action="store_true", help="Upload exported .tflite to OpenMV Flash and verify")
    args = ap.parse_args()

    res = train_fomo(
        dataset_dir=Path(args.dataset_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        face_weight=args.face_weight,
        output_tflite=Path(args.output),
    )

    if args.deploy:
        from training.deploy_tflite import upload_and_verify_tflite
        upload_and_verify_tflite(Path(res["tflite_path"]), remote_path="/fomo_face.tflite", bench_frames=20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
