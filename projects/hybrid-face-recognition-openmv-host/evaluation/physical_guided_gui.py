#!/usr/bin/env python3
"""Guided physical object placement & Human-in-the-Loop evaluation (Step 2).

Two sub-states for testing real physical SAR targets & adversarial distractors
on the floor:
  Sub-state A (Visual Guide):
    - Streams lightweight RGB565 JPEGs from the OpenMV Cam H7 Plus (or --mock).
    - Emits an audio alert cue and draws:
        * 1 RED rectangle  (OBJETIVO SAR)
        * N BLACK rectangles (DISTRACTOR ADVERSARIO)
        * Green DETECTABILITY zone (nearest verified) & Red NON-DETECTABILITY zone (farthest failed)
    - Starts close to the camera (tier 0) and steps farther away (up to tier 4)
      as detection succeeds; steps closer and advises illumination/background
      changes if detection fails.
    - User places real objects inside the boxes and presses SPACE.

  Sub-state B (Pure Evaluation):
    - Locks the rectangles as Ground Truth.
    - Switches the OpenMV to the candidate script (deployed_main.py) in fast
      TELEMETRY-only mode (no JPEG streaming), collects 100 frames, computes
      Recall, IoU, Centroid Error, FPS, and Distractor FPR penalty, and logs
      results to ``evaluation/logs/physical_eval_*.json``.

Usage
-----
  venv/bin/python evaluation/physical_guided_gui.py
  venv/bin/python evaluation/physical_guided_gui.py --distractors 2 --frames 100
  venv/bin/python evaluation/physical_guided_gui.py --mock --headless --auto --rounds 3
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil

os.environ.setdefault("DISPLAY", ":0.0")
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.firmware_builder import (  # noqa: E402
    SECTION_EXTRINSICS,
    SECTION_INTRINSICS,
    SECTION_VISION,
    _load_extrinsics_params,
    _load_intrinsics_params,
    _render_extrinsics_section,
    _render_intrinsics_section,
    _extract_vision_core,
)
from agent.llm_synthesizer import LLMSynthesizer, validate_micropython_candidate  # noqa: E402
from evaluation.fov_config import (  # noqa: E402
    DEFAULT_EXTRINSICS_PATH,
    DEFAULT_FOV_PATH,
    DEFAULT_INTRINSICS_PATH,
    CameraIntrinsics,
    FloorExtrinsics,
    FovCalibration,
)
from evaluation.metrics import (  # noqa: E402
    EvaluationReport,
    LevelMetrics,
    TelemetryRecord,
    compute_fitness,
    compute_iou,
)
from evaluation.mock_openmv import run_mock_script  # noqa: E402
from evaluation.openmv_runner import DEFAULT_LOG_DIR, parse_telemetry_line  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIB_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "fov_calib_script.py"
DEFAULT_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "deployed_main.py"
WIN = "SAR-EDGE-FORGE Guided Physical Placement"

MAX_RANGE_TIER = 4  # 0 (nearest/easiest) .. 4 (farthest/hardest)
FILTERS = ("none", "clahe", "mean", "gaussian", "temporal")
EXPOSURE_PRESETS_US = (0, 160000, 210000, 280000)  # 0 = auto + LOW_LIGHT_BOOST


# =============================================================================
#  Audio cue helper (non-blocking)
# =============================================================================
def play_attention_cue(freq_hz: int = 880, duration_ms: int = 160) -> None:
    """Emit a brief non-blocking attention sound when prompting object placement."""
    sys.stdout.write("\a")
    sys.stdout.flush()
    player = shutil.which("paplay") or shutil.which("aplay")
    if not player:
        return

    def _play() -> None:
        try:
            sr = 22050
            n = int(sr * duration_ms / 1000.0)
            t = np.linspace(0, duration_ms / 1000.0, n, endpoint=False)
            env = np.minimum(1.0, np.minimum(t * 40.0, (duration_ms / 1000.0 - t) * 40.0))
            samples = (np.sin(2.0 * math.pi * freq_hz * t) * env * 12000).astype(np.int16)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                with wave.open(tmp.name, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(samples.tobytes())
                subprocess.run([player, tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        except Exception:
            pass

    threading.Thread(target=_play, daemon=True).start()


# =============================================================================
#  Dynamic placement generator (near -> far probing)
# =============================================================================
def generate_placement_rects(
    cam_w: int,
    cam_h: int,
    range_tier: int,
    num_distractors: int,
    rng: np.random.Generator,
    base_size: Optional[Tuple[float, float]] = None,
    base_tier: int = 0,
    size_scale: float = 1.0,
) -> Tuple[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]:
    """Generate 1 red target rect and N black distractor rects at ``range_tier``.

    Smaller default boxes (28x22 at tier 0 down to 14x11 at tier 4) that shrink
    with distance and adapt dynamically to the detected target's ``base_size``.
    """
    tier = int(np.clip(range_tier, 0, MAX_RANGE_TIER))
    y_frac = 0.72 - tier * 0.145
    if base_size is not None:
        # Scale measured object bbox size smoothly across perspective tiers
        persp = max(0.45, min(1.8, (1.0 - tier * 0.14) / max(0.35, 1.0 - base_tier * 0.14)))
        w_px = int(np.clip(round(base_size[0] * persp * size_scale), 10, int(cam_w * 0.35)))
        h_px = int(np.clip(round(base_size[1] * persp * size_scale), 10, int(cam_h * 0.35)))
    else:
        w_px = max(12, int(round((28 - tier * 3.5) * size_scale)))
        h_px = max(10, int(round((22 - tier * 2.8) * size_scale)))

    margin_x = max(16, int(cam_w * 0.12))
    cx = int(rng.integers(margin_x + w_px // 2, max(margin_x + w_px // 2 + 1, cam_w - margin_x - w_px // 2)))
    cy = int(np.clip(round(cam_h * y_frac + rng.uniform(-10, 10)), h_px // 2 + 14, cam_h - h_px // 2 - 14))
    target_rect = (cx - w_px // 2, cy - h_px // 2, w_px, h_px)

    distractors: List[Tuple[int, int, int, int]] = []
    for _ in range(num_distractors):
        dw = max(10, int(round(w_px * rng.uniform(0.90, 1.15))))
        dh = max(10, int(round(h_px * rng.uniform(0.90, 1.15))))
        for _attempt in range(30):
            dx = int(rng.integers(14, max(15, cam_w - dw - 14)))
            dy = int(rng.integers(24, max(25, cam_h - dh - 24)))
            cand = (dx, dy, dw, dh)
            if compute_iou(cand, target_rect) > 0.0:
                continue
            pad_t = (target_rect[0] - 10, target_rect[1] - 10, target_rect[2] + 20, target_rect[3] + 20)
            if compute_iou(cand, pad_t) > 0.0:
                continue
            if any(compute_iou(cand, d) > 0.05 for d in distractors):
                continue
            distractors.append(cand)
            break

    return target_rect, distractors


def _rect_center(r: Tuple[int, int, int, int]) -> Tuple[float, float]:
    return (r[0] + r[2] * 0.5, r[1] + r[3] * 0.5)


def _point_in_rect(px: float, py: float, r: Tuple[int, int, int, int], pad: int = 3) -> bool:
    return (r[0] - pad) <= px <= (r[0] + r[2] + pad) and (r[1] - pad) <= py <= (r[1] + r[3] + pad)


# =============================================================================
#  Mock floor scene renderer (for offline validation)
# =============================================================================
def render_mock_floor_frame(
    cam_w: int,
    cam_h: int,
    target_rect: Tuple[int, int, int, int],
    distractor_rects: List[Tuple[int, int, int, int]],
    range_tier: int,
    rng: np.random.Generator,
    illumination: float = 1.0,
) -> np.ndarray:
    """Synthesize a realistic physical floor frame with placed SAR object & distractors."""
    frame = np.full((cam_h, cam_w, 3), (96, 102, 108), dtype=np.uint8)
    noise = rng.normal(0.0, 4.0, frame.shape).astype(np.float32)
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Simulate physical distractors (warm skin/cardboard/wood tones & dull amber)
    dist_colors = [(52, 88, 128), (72, 105, 148), (44, 72, 118)]
    for i, (dx, dy, dw, dh) in enumerate(distractor_rects):
        cv2.ellipse(frame, (dx + dw // 2, dy + dh // 2), (max(3, dw // 2 - 1), max(3, dh // 2 - 1)),
                    0, 0, 360, dist_colors[i % len(dist_colors)], -1, cv2.LINE_AA)

    # Simulate physical orange SAR target placed in red box (contrast/size degrades at far tier)
    tx, ty, tw, th = target_rect
    # Far range (tier >= 4) attenuates & blurs small target to exercise limit detection
    atten = max(0.30, 1.0 - max(0, range_tier - 2) * 0.34)
    tgt_col = (
        int(18 * atten + 115 * (1 - atten)),
        int(92 * atten + 118 * (1 - atten)),
        int(248 * atten + 122 * (1 - atten)),
    )
    cv2.rectangle(frame, (tx + 1, ty + 1), (tx + tw - 2, ty + th - 2), tgt_col, -1)

    if abs(illumination - 1.0) > 1e-2:
        frame = cv2.convertScaleAbs(frame, alpha=illumination, beta=0)
    if range_tier >= 3:
        frame = cv2.GaussianBlur(frame, (3, 3), 0.7 + (range_tier - 2) * 0.6)
    return frame


# =============================================================================
#  Camera preview worker (Sub-state A)
# =============================================================================
class _PreviewStream(threading.Thread):
    def __init__(self, port: Optional[str], rotate_mode: str, image_filter: str = "none", exposure_us: int = 0):
        super().__init__(daemon=True)
        self.port = port
        self.rotate_mode = rotate_mode
        self.image_filter = image_filter if image_filter != "temporal" else "none"
        self.exposure_us = exposure_us
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.status = "connecting"
        self.error = ""

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        code = patch_constants(
            CALIB_SCRIPT.read_text(),
            ROTATE_MODE=self.rotate_mode,
            USE_RGB565=True,
            FIND_TAGS=False,
            PREVIEW_EVERY=1,
            PREVIEW_QUALITY=45,
            EXPOSURE_US=self.exposure_us,
            IMAGE_FILTER=self.image_filter,
        )
        try:
            with OpenMVLink(self.port) as cam:
                self.port = cam.port
                with self.lock:
                    self.status = "starting (exposure 1.5s)"
                cam.start_script(code)
                for ln in cam.lines():
                    if self._stop.is_set():
                        break
                    if not ln:
                        continue
                    if ln.startswith("FRAME:"):
                        try:
                            buf = np.frombuffer(base64.b64decode(ln[6:]), np.uint8)
                            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                            if img is not None:
                                with self.lock:
                                    self.frame = img
                                    self.status = "live JPEG preview"
                        except Exception:
                            pass
                cam.stop()
        except Exception as e:
            with self.lock:
                self.status = "error"
                self.error = str(e).strip().splitlines()[-1][:120]


# =============================================================================
#  Sub-state B evaluation & adaptive range logic
# =============================================================================
def evaluate_physical_round(
    records: List[TelemetryRecord],
    target_rect: Tuple[int, int, int, int],
    distractor_rects: List[Tuple[int, int, int, int]],
    memory_errors: int,
    crashed: bool,
    error: str,
) -> dict:
    n = len(records)
    if n == 0:
        return {
            "frames": 0, "recall": 0.0, "iou": 0.0, "centroid_err_px": 999.0,
            "fpr": 1.0, "distractor_hits": 0, "fps": 0.0, "memory_errors": memory_errors,
            "crashed": True, "error": error or "No TELEMETRY frames received",
            "fitness": 0.0, "meets_min": False,
        }

    tcx, tcy = _rect_center(target_rect)
    tp = 0
    fp_distractor = 0
    fp_other = 0
    ious: List[float] = []
    errs: List[float] = []
    tp_ws: List[int] = []
    tp_hs: List[int] = []
    fps_vals = [r.fps for r in records if r.fps > 0]

    for r in records:
        if not r.detected:
            continue
        pb = tuple(r.bbox[:4]) if len(r.bbox) == 4 else (0, 0, 0, 0)
        iou = compute_iou(pb, target_rect)
        err = math.hypot(r.cx - tcx, r.cy - tcy)
        hit_distractor = any(
            _point_in_rect(r.cx, r.cy, d) or compute_iou(pb, d) >= 0.10
            for d in distractor_rects
        )
        if hit_distractor:
            fp_distractor += 1
        elif iou >= 0.15 or err <= 24.0:
            tp += 1
            ious.append(iou)
            errs.append(err)
            if pb[2] > 0 and pb[3] > 0:
                tp_ws.append(pb[2])
                tp_hs.append(pb[3])
        else:
            fp_other += 1

    recall = tp / float(n)
    fpr = (fp_distractor * 1.5 + fp_other) / float(n)  # heavy penalty for locking onto adversarial distractors
    fpr_clamped = min(1.0, fpr)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_err = float(np.mean(errs)) if errs else 999.0
    mean_fps = float(np.mean(fps_vals)) if fps_vals else 0.0
    med_bw = float(np.median(tp_ws)) if tp_ws else None
    med_bh = float(np.median(tp_hs)) if tp_hs else None

    fitness, meets_min, _ = compute_fitness(
        recall, mean_iou, mean_err, fpr_clamped, mean_fps, memory_errors, crashed
    )
    return {
        "frames": n,
        "recall": round(recall, 4),
        "iou": round(mean_iou, 4),
        "centroid_err_px": round(mean_err, 2),
        "fpr": round(fpr_clamped, 4),
        "distractor_hits": fp_distractor,
        "other_fp": fp_other,
        "fps": round(mean_fps, 2),
        "memory_errors": memory_errors,
        "crashed": crashed,
        "error": error,
        "fitness": fitness,
        "meets_min": meets_min,
        "detected_size": None if med_bw is None else [round(med_bw, 1), round(med_bh, 1)],
    }


def _window_closed(win_name: str) -> bool:
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _sample_box_lab_stats(
    frame_bgr: Optional[np.ndarray], rect: Tuple[int, int, int, int]
) -> Optional[Tuple[float, float, float, float, float]]:
    """Return (L_mean, a_p15, a_med, b_p15, b_med) in OpenMV LAB units for ``rect``."""
    if frame_bgr is None:
        return None
    x, y, w, h = rect
    ih, iw = frame_bgr.shape[:2]
    x0, y0 = max(0, x + 2), max(0, y + 2)
    x1, y1 = min(iw, x + max(3, w - 2)), min(ih, y + max(3, h - 2))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32) * (100.0 / 255.0)
    a = lab[..., 1].astype(np.float32) - 128.0
    b = lab[..., 2].astype(np.float32) - 128.0
    return (
        float(np.mean(L)),
        float(np.percentile(a, 15)),
        float(np.median(a)),
        float(np.percentile(b, 15)),
        float(np.median(b)),
    )


class AgenticPhysicalTuner:
    """Closed-loop Agentic AI adapter for real physical SAR evaluation rounds.

    Invoked on demand (key ``A``) or automatically when ``--agentic`` is active
    and a physical round fails Recall / FPR / IoU thresholds. Extracts empirical
    LAB/lighting failure diagnostics, calls ``LLMSynthesizer``, validates safety,
    and re-assembles 3-section firmware preserving active Intrinsics & Extrinsics.
    """

    def __init__(self, rotate_mode: str, intrinsics_path: Path, extrinsics_path: Path, backend: str = "auto"):
        self.rotate_mode = rotate_mode
        self.intrinsics_path = Path(intrinsics_path)
        self.extrinsics_path = Path(extrinsics_path)
        self.synth = LLMSynthesizer(backend=backend, rotate_cw=(rotate_mode == "cw"))
        self.gen_idx = 0
        self.history: List[dict] = []

    def tune_candidate(
        self,
        current_code: str,
        res: dict,
        range_tier: int,
        preview_bgr: Optional[np.ndarray],
        target_rect: Tuple[int, int, int, int],
        distractor_rects: List[Tuple[int, int, int, int]],
        cam_w: int,
        cam_h: int,
    ) -> Tuple[str, str, str]:
        """Return ``(new_3section_code, tag, rationale)``."""
        self.gen_idx += 1
        rec = float(res.get("recall", 0.0))
        fpr = float(res.get("fpr", 0.0))
        iou = float(res.get("iou", 0.0))
        err = float(res.get("centroid_err_px", 999.0))
        fps = float(res.get("fps", 0.0))
        n = max(1, int(res.get("frames", 100)))

        # Map physical failure signatures to standard EvaluationReport levels
        diag: List[str] = [f"Physical HIL tier={range_tier}: recall={rec:.2f}, fpr={fpr:.2f}, iou={iou:.2f}, fps={fps:.1f}"]
        tgt_lab = _sample_box_lab_stats(preview_bgr, target_rect)
        if tgt_lab is not None:
            diag.append(
                f"Target empirical LAB: L={tgt_lab[0]:.1f}, a_p15={tgt_lab[1]:.1f}, a_med={tgt_lab[2]:.1f}, b_med={tgt_lab[4]:.1f}"
            )
        lvl_map = {
            2: LevelMetrics(
                level=2, level_name="Physical Lighting/Smoke", frames_evaluated=n,
                positive_frames=n, negative_frames=0, true_positives=int(round(rec * n)),
                false_positives=int(round(fpr * n)), false_negatives=max(0, n - int(round(rec * n))),
                recall=rec, fpr=fpr, mean_iou=iou, mean_iou_all_pos=iou * rec,
                mean_centroid_err_px=err, mean_fps=fps, min_fps=fps,
            ),
            4: LevelMetrics(
                level=4, level_name="Physical Distractors", frames_evaluated=n,
                positive_frames=n, negative_frames=0, true_positives=int(round(rec * n)),
                false_positives=int(round(fpr * n)), false_negatives=max(0, n - int(round(rec * n))),
                recall=rec, fpr=fpr, mean_iou=iou, mean_iou_all_pos=iou * rec,
                mean_centroid_err_px=err, mean_fps=fps, min_fps=fps,
            ),
            5: LevelMetrics(
                level=5, level_name="Physical Far Tier", frames_evaluated=n,
                positive_frames=n, negative_frames=0, true_positives=int(round(rec * n)),
                false_positives=int(round(fpr * n)), false_negatives=max(0, n - int(round(rec * n))),
                recall=rec, fpr=fpr, mean_iou=iou, mean_iou_all_pos=iou * rec,
                mean_centroid_err_px=err, mean_fps=fps, min_fps=fps,
            ),
        }
        report = EvaluationReport(
            candidate_path="physical_guided_hil",
            mock=False,
            levels=[lvl_map[2], lvl_map[4], lvl_map[5]],
            overall_recall=rec,
            overall_fpr=fpr,
            overall_iou=iou,
            overall_centroid_err_px=err,
            overall_fps=fps,
            total_memory_errors=int(res.get("memory_errors", 0)),
            any_crashed=bool(res.get("crashed", False)),
            fitness_score=float(res.get("fitness", 0.0)),
            meets_minimum_targets=bool(res.get("meets_min", False)),
            meets_optimal_targets=False,
            failure_diagnosis=diag,
        )

        # Avoid gen_idx==1 fixed baseline rewrite if we already run dual-tier deployed_main
        syn = self.synth.synthesize(max(2, self.gen_idx + 1), current_code, report, self.history)
        tuned_core_code = syn.code

        # Empirical physical LAB/footprint adaptation on top of synthesized vision core
        extra_notes: List[str] = []
        if tgt_lab is not None and rec < 0.85:
            a_p15 = tgt_lab[1]
            if 6.0 <= a_p15 < 18.0:
                new_a = max(8, int(round(a_p15)) - 2)
                tuned_core_code = patch_constants(
                    tuned_core_code,
                    CORE_THRESH=[(max(8, int(tgt_lab[0]) - 18), 94, new_a, 127, -10, 127)],
                    SMOKE_THRESH=[(8, 96, max(6, new_a - 3), 127, -14, 127)],
                )
                extra_notes.append(f"empirical a_min->{new_a}")
        if range_tier >= 3 and rec < 0.85:
            tuned_core_code = patch_constants(
                tuned_core_code, CORE_MIN_PX=12, SMOKE_MIN_PX=16, STRIDE_X=1, STRIDE_Y=1
            )
            extra_notes.append("small-far px=12/16")

        # Re-wrap synthesized VISION_CORE cleanly inside calibrated INTRINSICS + EXTRINSICS
        rot_mode, rot_cw, cw, ch, K, dist = _load_intrinsics_params(self.intrinsics_path, DEFAULT_FOV_PATH)
        H_p2c, poly, fsz = _load_extrinsics_params(self.extrinsics_path, cw, ch)
        assembled = (
            _render_intrinsics_section(rot_mode, rot_cw, K, dist)
            + "\n"
            + _render_extrinsics_section(H_p2c, poly, fsz)
            + "\n"
            + _extract_vision_core(tuned_core_code)
        )
        ok, issues = validate_micropython_candidate(assembled)
        if not ok:
            raise RuntimeError(f"Agentic physical firmware invalid: {issues}")

        cand_dir = PROJECT_ROOT / "openmv_firmware" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cand_file = cand_dir / f"phys_agent_g{self.gen_idx:02d}_{syn.tag}.py"
        cand_file.write_text(assembled)

        rationale = syn.rationale + (f" [{', '.join(extra_notes)}]" if extra_notes else "")
        self.history.append({
            "gen": self.gen_idx, "tag": syn.tag, "backend": syn.backend_used,
            "rationale": rationale, "recall": rec, "fpr": fpr, "iou": iou, "fitness": res.get("fitness", 0.0),
        })
        return assembled, syn.tag, rationale


def diagnose_lighting_or_bg(frame_bgr: Optional[np.ndarray]) -> str:
    if frame_bgr is None:
        return "NO DETECTION: Check camera lighting and ensure strong color contrast against floor."
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_mean = float(lab[..., 0].mean()) * (100.0 / 255.0)
    a_mean = float(lab[..., 1].mean()) - 128.0
    if l_mean < 24.0:
        return "NO DETECTION: Scene too dark (L=%.0f) -> INCREASE illumination." % l_mean
    if l_mean > 86.0:
        return "NO DETECTION: Scene overexposed (L=%.0f) -> REDUCE glare/lighting." % l_mean
    if a_mean > 12.0:
        return "NO DETECTION: Floor background too warm/reddish -> use cooler/darker background."
    return "NO DETECTION: Adjust illumination or use a darker/contrasting floor background."


# =============================================================================
#  Main Guided GUI Loop
# =============================================================================
class PhysicalGuidedSession:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.intr = CameraIntrinsics.load(Path(args.intrinsics)) if Path(args.intrinsics).exists() else None
        self.ext = FloorExtrinsics.load(Path(args.extrinsics)) if Path(args.extrinsics).exists() else None

        if args.rotate:
            self.rotate_mode = args.rotate
        elif self.ext:
            self.rotate_mode = self.ext.rotate_mode
        elif self.intr:
            self.rotate_mode = self.intr.rotate_mode
        elif DEFAULT_FOV_PATH.exists():
            self.rotate_mode = "cw" if FovCalibration.load(DEFAULT_FOV_PATH).rotate_cw else "ccw"
        else:
            self.rotate_mode = "ccw"

        self.cam_w, self.cam_h = (240, 320) if self.rotate_mode in ("cw", "ccw") else (320, 240)
        self.rng = np.random.default_rng(args.seed)
        self.range_tier = 0
        self.num_distractors = args.distractors
        self.target_perf_recall = 0.85

        # Hardware-limit tracking across rounds
        self.max_detectable_tier: Optional[int] = None
        self.min_failed_tier: Optional[int] = None
        self.tier_y_bounds: Dict[int, Tuple[int, int]] = {}
        self.learned_box_size: Optional[Tuple[float, float]] = None
        self.learned_box_tier: int = 0
        self.box_scale: float = args.box_scale
        self.filter_idx: int = FILTERS.index(args.filter) if args.filter in FILTERS else 0
        self.exp_idx: int = EXPOSURE_PRESETS_US.index(args.exposure_us) if args.exposure_us in EXPOSURE_PRESETS_US else 0
        self.exposure_us: int = args.exposure_us
        self.extra_gain_db: float = args.extra_gain_db
        self.advice_banner = "Place physical SAR target in RED box, distractors in BLACK boxes. Press SPACE."
        self.last_result: Optional[dict] = None
        self.history: List[dict] = []
        self.agentic_enabled: bool = bool(getattr(args, "agentic", False))
        self.tuner = AgenticPhysicalTuner(
            self.rotate_mode,
            Path(args.intrinsics),
            Path(args.extrinsics),
            backend=getattr(args, "agent_backend", "auto"),
        )
        self.best_phys_fitness: float = -1e9
        self.best_phys_code: Optional[str] = None
        self.agentic_events: List[dict] = []

        self._raw_code = Path(args.script).read_text()
        self.eval_code = self._build_eval_code()

    @property
    def active_filter(self) -> str:
        return FILTERS[self.filter_idx]

    def _build_eval_code(self) -> str:
        kw = {
            "ROTATE_90_CW": (self.rotate_mode == "cw"),
            "ROTATE_MODE": self.rotate_mode,
        }
        if "IMAGE_FILTER" in self._raw_code:
            kw["IMAGE_FILTER"] = self.active_filter
        if "EXPOSURE_US" in self._raw_code:
            kw["EXPOSURE_US"] = self.exposure_us
        if "EXTRA_GAIN_DB" in self._raw_code:
            kw["EXTRA_GAIN_DB"] = self.extra_gain_db
        return patch_constants(self._raw_code, **kw)

    def _new_rects(self) -> Tuple[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]:
        t, ds = generate_placement_rects(
            self.cam_w,
            self.cam_h,
            self.range_tier,
            self.num_distractors,
            self.rng,
            base_size=self.learned_box_size,
            base_tier=self.learned_box_tier,
            size_scale=self.box_scale,
        )
        self.tier_y_bounds[self.range_tier] = (t[1], t[1] + t[3])
        return t, ds

    def _run_substate_b_usb(
        self, target_rect: Tuple[int, int, int, int], distractor_rects: List[Tuple[int, int, int, int]]
    ) -> dict:
        records: List[TelemetryRecord] = []
        mem_err = 0
        crashed = False
        err = ""
        try:
            with OpenMVLink(self.args.port) as cam:
                cam.start_script(self.eval_code)
                for ln in cam.lines(timeout=max(18.0, self.args.frames / 10.0 + 10.0)):
                    if not ln:
                        continue
                    rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                    if rec is not None:
                        records.append(rec)
                        if len(records) >= self.args.frames:
                            break
                cam.stop()
        except OpenMVError as e:
            crashed = True
            err = str(e).strip().splitlines()[-1][:160]
            print(f"[physical] USB OpenMVError: {err}", flush=True)
            if "MemoryError" in str(e):
                mem_err += 1
        except Exception as e:
            crashed = True
            err = f"{type(e).__name__}: {e}"[:160]
            print(f"[physical] USB Error: {err}", flush=True)
        return evaluate_physical_round(records, target_rect, distractor_rects, mem_err, crashed, err)

    def _run_substate_b_mock(
        self, target_rect: Tuple[int, int, int, int], distractor_rects: List[Tuple[int, int, int, int]]
    ) -> dict:
        def next_cam():
            img = render_mock_floor_frame(
                self.cam_w, self.cam_h, target_rect, distractor_rects, self.range_tier, self.rng
            )
            return img, target_rect

        res = run_mock_script(
            self.eval_code,
            next_cam_frame=next_cam,
            max_snapshots=self.args.frames,
            rotate_cw_expected=(self.rotate_mode == "cw"),
        )
        records = [r for _, ln in res.telemetry_pairs if (r := parse_telemetry_line(ln)) is not None]
        return evaluate_physical_round(
            records, target_rect, distractor_rects, res.memory_errors, res.crashed, res.error
        )

    def _trigger_agentic_tune(
        self,
        res: dict,
        preview_bgr: Optional[np.ndarray],
        target_rect: Tuple[int, int, int, int],
        distractor_rects: List[Tuple[int, int, int, int]],
    ) -> None:
        try:
            new_code, tag, rationale = self.tuner.tune_candidate(
                self._raw_code, res, self.range_tier, preview_bgr, target_rect, distractor_rects, self.cam_w, self.cam_h
            )
            self._raw_code = new_code
            self.eval_code = self._build_eval_code()
            self.agentic_events.append({"gen": self.tuner.gen_idx, "tag": tag, "rationale": rationale})
            self.advice_banner = f"[AGENTIC g{self.tuner.gen_idx}:{tag}] {rationale}"
            print(f"[physical][agentic] Synthesized candidate '{tag}': {rationale}", flush=True)
        except Exception as e:
            self.advice_banner = f"[AGENTIC ERROR] {e}"
            print(f"[physical][agentic] Tune failed: {e}", flush=True)

    def _adapt_range_from_result(
        self,
        res: dict,
        preview_bgr: Optional[np.ndarray],
        target_rect: Tuple[int, int, int, int] = (0, 0, 0, 0),
        distractor_rects: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> None:
        rec = res["recall"]
        fpr = res["fpr"]
        tier = self.range_tier
        fit = float(res.get("fitness", 0.0))

        # Hill-climb protection: track best firmware and roll back if an agentic mutation drops Recall badly
        if fit >= self.best_phys_fitness and rec >= 0.5:
            self.best_phys_fitness = fit
            self.best_phys_code = self._raw_code
            if self.tuner.gen_idx > 0 and not getattr(self.args, "no_promote", False):
                Path(self.args.script).write_text(self._raw_code)
                print(f"[physical][agentic] Promoted improved firmware (fitness={fit:.2f}) -> {self.args.script}", flush=True)
        elif self.tuner.gen_idx > 0 and rec < 0.25 and self.best_phys_code is not None:
            self._raw_code = self.best_phys_code
            self.eval_code = self._build_eval_code()
            print("[physical][agentic] Rolled back to previous best firmware.", flush=True)

        # Dynamically adapt placement box size to the real detected object's footprint
        if res.get("detected_size") and rec >= 0.30:
            dw, dh = float(res["detected_size"][0]) * 1.15, float(res["detected_size"][1]) * 1.15
            self.learned_box_size = (dw, dh)
            self.learned_box_tier = tier

        if rec == 0.0:
            if self.min_failed_tier is None or tier < self.min_failed_tier:
                self.min_failed_tier = tier
            if self.agentic_enabled:
                self._trigger_agentic_tune(res, preview_bgr, target_rect, distractor_rects or [])
            else:
                self.advice_banner = diagnose_lighting_or_bg(preview_bgr)
                self.target_perf_recall = max(0.65, self.target_perf_recall - 0.10)
                self.range_tier = max(0, tier - 1)
        elif rec < self.target_perf_recall or fpr > 0.08:
            if self.min_failed_tier is None or tier < self.min_failed_tier:
                self.min_failed_tier = tier
            if self.agentic_enabled:
                self._trigger_agentic_tune(res, preview_bgr, target_rect, distractor_rects or [])
            else:
                self.target_perf_recall = max(0.65, self.target_perf_recall - 0.05)
                self.advice_banner = (
                    f"LIMIT REACHED (Rec={rec*100:.0f}%, FPR={fpr*100:.0f}%). "
                    f"Target lowered to {self.target_perf_recall*100:.0f}% & stepping closer."
                )
                self.range_tier = max(0, tier - 1)
        else:
            if self.max_detectable_tier is None or tier > self.max_detectable_tier:
                self.max_detectable_tier = tier
            if tier < MAX_RANGE_TIER:
                self.range_tier = tier + 1
                self.advice_banner = (
                    f"EASY LOCK at tier {tier} (Rec={rec*100:.0f}%, FPR={fpr*100:.0f}%). "
                    f"Increasing range -> tier {self.range_tier}."
                )
            else:
                self.advice_banner = f"MAX RANGE TIER {tier} PASSED! (Rec={rec*100:.0f}%, Fitness={res['fitness']:.1f})"

    def _draw_overlay(
        self,
        cam_bgr: np.ndarray,
        target_rect: Tuple[int, int, int, int],
        distractor_rects: List[Tuple[int, int, int, int]],
        substate: str,
    ) -> np.ndarray:
        scale = 2
        W, H = self.cam_w * scale, self.cam_h * scale
        side_w = 380
        canvas = np.full((H, W + side_w, 3), 24, dtype=np.uint8)
        view = cv2.resize(cam_bgr, (W, H), interpolation=cv2.INTER_NEAREST)

        # Draw calibrated floor polygon if extrinsics exist
        if self.ext is not None:
            pts = np.round(np.array(self.ext.floor_poly_px) * scale).astype(np.int32)
            cv2.polylines(view, [pts], True, (180, 160, 40), 1, cv2.LINE_AA)

        # Draw Detectability (nearest/verified) & Non-Detectability (farthest/failed) zones
        if self.max_detectable_tier is not None:
            y_lim = int(round((0.72 - self.max_detectable_tier * 0.145) * H)) - 22
            y_lim = max(0, min(H - 1, y_lim))
            overlay = view.copy()
            cv2.rectangle(overlay, (0, y_lim), (W, H), (0, 120, 0), -1)
            cv2.addWeighted(overlay, 0.18, view, 0.82, 0, view)
            cv2.line(view, (0, y_lim), (W, y_lim), (0, 220, 0), 2)
            cv2.putText(view, f"DETECTABLE ZONE (<= tier {self.max_detectable_tier})", (8, max(16, y_lim + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        if self.min_failed_tier is not None:
            y_fail = int(round((0.72 - self.min_failed_tier * 0.145) * H)) + 22
            y_fail = max(18, min(H - 1, y_fail))
            overlay = view.copy()
            cv2.rectangle(overlay, (0, 0), (W, y_fail), (0, 0, 140), -1)
            cv2.addWeighted(overlay, 0.22, view, 0.78, 0, view)
            cv2.line(view, (0, y_fail), (W, y_fail), (0, 60, 255), 2)
            cv2.putText(view, f"NON-DETECTABLE LIMIT (tier >= {self.min_failed_tier})", (8, max(18, y_fail - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 110, 255), 1, cv2.LINE_AA)

        # Draw N BLACK distractor rectangles
        for idx, (dx, dy, dw, dh) in enumerate(distractor_rects):
            p0, p1 = (dx * scale, dy * scale), ((dx + dw) * scale, (dy + dh) * scale)
            cv2.rectangle(view, p0, p1, (0, 0, 0), 3)
            cv2.rectangle(view, p0, p1, (190, 190, 190), 1)
            cv2.putText(view, f"DISTRACTOR {idx+1}", (p0[0], max(14, p0[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 230, 230), 1, cv2.LINE_AA)

        # Draw 1 RED SAR target rectangle
        tx, ty, tw, th = target_rect
        tp0, tp1 = (tx * scale, ty * scale), ((tx + tw) * scale, (ty + th) * scale)
        cv2.rectangle(view, tp0, tp1, (0, 0, 255), 3)
        cv2.putText(view, "OBJETIVO SAR", (tp0[0], max(16, tp0[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 60, 255), 2, cv2.LINE_AA)

        canvas[:, :W] = view

        # Right status & telemetry panel
        sx = W + 14
        cv2.putText(canvas, "PHYSICAL GUIDED HIL", (sx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"State: {substate}", (sx, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 140), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Range Tier: {self.range_tier}/{MAX_RANGE_TIER}  (0=near, {MAX_RANGE_TIER}=far)",
                    (sx, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Target Recall Gate: {self.target_perf_recall*100:.0f}% | Distractors: {self.num_distractors}",
                    (sx, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1, cv2.LINE_AA)
        exp_lbl = "AUTO+" if self.exposure_us == 0 else f"{self.exposure_us//1000}ms"
        cv2.putText(canvas, f"Filter: {self.active_filter} | Exp: {exp_lbl} | Box: {self.box_scale:.2f}x",
                    (sx, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (200, 220, 180), 1, cv2.LINE_AA)

        if self.ext is not None:
            tcx, tcy = _rect_center(target_rect)
            cm = cv2.perspectiveTransform(np.float64([[[tcx, tcy]]]), self.ext.pix_to_cm_matrix()).reshape(2)
            cv2.putText(canvas, f"Target Floor Pos: ({cm[0]:.1f}, {cm[1]:.1f}) cm",
                        (sx, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 230, 255), 1, cv2.LINE_AA)

        # Advice banner (wrapped)
        y_adv = 172
        words = self.advice_banner.split()
        line = ""
        for w in words:
            if len(line) + len(w) + 1 > 40:
                cv2.putText(canvas, line, (sx, y_adv), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)
                y_adv += 20
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            cv2.putText(canvas, line, (sx, y_adv), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)

        if self.last_result is not None:
            r = self.last_result
            ry = 245
            cv2.putText(canvas, "LAST ROUND METRICS (100 frames):", (sx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            rows = [
                f"Recall:  {r['recall']*100:5.1f}%   IoU: {r['iou']:.3f}",
                f"Err:     {r['centroid_err_px']:5.2f} px  FPS: {r['fps']:.1f}",
                f"FPR:     {r['fpr']*100:5.1f}%  (Distractor hits: {r['distractor_hits']})",
                f"Fitness: {r['fitness']:5.2f}   Pass: {r['meets_min']}",
            ]
            for i, txt in enumerate(rows):
                col = (0, 230, 0) if r["meets_min"] else (80, 170, 255)
                cv2.putText(canvas, txt, (sx, ry + 26 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        controls = [
            f"CONTROLS (Sub-state A | Agentic={'ON' if self.agentic_enabled else 'OFF'}):",
            " SPACE   Run 100-frame Eval (Sub-state B)",
            " R       Regenerate boxes  | [ / ] Box size",
            " N / F   Step Nearer / Farther",
            " I / E   Cycle Filter / Exposure",
            " A       Trigger Agentic AI Auto-Tune",
            " Q / ESC Quit",
        ]
        cy0 = H - 155
        for i, txt in enumerate(controls):
            cv2.putText(canvas, txt, (sx, cy0 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (185, 185, 185), 1, cv2.LINE_AA)
        return canvas

    def run(self) -> int:
        headless = self.args.headless
        if not headless:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

        DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        rounds_done = 0

        quit_now = False
        try:
            while (self.args.rounds == 0 or rounds_done < self.args.rounds) and not quit_now:
                target_rect, distractor_rects = self._new_rects()
                if not headless:
                    play_attention_cue()

                last_preview: Optional[np.ndarray] = None
                proceed = False

                if self.args.mock:
                    # Sub-state A (Mock preview)
                    last_preview = render_mock_floor_frame(
                        self.cam_w, self.cam_h, target_rect, distractor_rects, self.range_tier, self.rng
                    )
                    if self.args.auto:
                        proceed = True
                    elif not headless:
                        while True:
                            disp = self._draw_overlay(last_preview, target_rect, distractor_rects, "A: VISUAL GUIDE (MOCK)")
                            cv2.imshow(WIN, disp)
                            k = cv2.waitKey(40) & 0xFF
                            if k == ord(" "):
                                proceed = True
                                break
                            if k in (ord("q"), ord("Q"), 27) or _window_closed(WIN):
                                quit_now = True
                                break
                            if k in (ord("a"), ord("A")):
                                base_res = self.last_result or {"recall": 0.5, "fpr": 0.0, "iou": 0.5, "fps": 25.0, "frames": self.args.frames}
                                self._trigger_agentic_tune(base_res, last_preview, target_rect, distractor_rects)
                            if k in (ord("r"), ord("R")):
                                target_rect, distractor_rects = self._new_rects()
                            elif k in (ord("n"), ord("N")):
                                self.range_tier = max(0, self.range_tier - 1)
                                target_rect, distractor_rects = self._new_rects()
                            elif k in (ord("f"), ord("F")):
                                self.range_tier = min(MAX_RANGE_TIER, self.range_tier + 1)
                                target_rect, distractor_rects = self._new_rects()
                            elif k in (ord("+"), ord("=")):
                                self.num_distractors = min(6, self.num_distractors + 1)
                                target_rect, distractor_rects = self._new_rects()
                            elif k in (ord("-"), ord("_")):
                                self.num_distractors = max(0, self.num_distractors - 1)
                                target_rect, distractor_rects = self._new_rects()
                            last_preview = render_mock_floor_frame(
                                self.cam_w, self.cam_h, target_rect, distractor_rects, self.range_tier, self.rng
                            )
                else:
                    # Sub-state A (Real OpenMV JPEG guide)
                    port = self.args.port or find_openmv_port()
                    if not port:
                        raise SystemExit("ERROR: No OpenMV detected on USB. Connect camera or use --mock.")
                    restart_preview = True
                    while restart_preview and not quit_now and not proceed:
                        restart_preview = False
                        prev_thread = _PreviewStream(port, self.rotate_mode, self.active_filter, self.exposure_us)
                        prev_thread.start()
                        try:
                            while True:
                                with prev_thread.lock:
                                    fr = None if prev_thread.frame is None else prev_thread.frame.copy()
                                    st = prev_thread.status
                                if fr is not None:
                                    last_preview = fr
                                    disp = self._draw_overlay(fr, target_rect, distractor_rects, f"A: VISUAL GUIDE ({st})")
                                else:
                                    blank = np.zeros((self.cam_h, self.cam_w, 3), dtype=np.uint8)
                                    disp = self._draw_overlay(blank, target_rect, distractor_rects, f"A: {st}")
                                cv2.imshow(WIN, disp)

                                if self.args.auto and fr is not None:
                                    proceed = True
                                    break

                                k = cv2.waitKey(25) & 0xFF
                                if k == ord(" ") and fr is not None:
                                    proceed = True
                                    break
                                if k in (ord("q"), ord("Q"), 27) or _window_closed(WIN):
                                    quit_now = True
                                    break
                                if k in (ord("a"), ord("A")):
                                    base_res = self.last_result or {"recall": 0.5, "fpr": 0.0, "iou": 0.5, "fps": 15.0, "frames": self.args.frames}
                                    self._trigger_agentic_tune(base_res, last_preview, target_rect, distractor_rects)
                                if k in (ord("r"), ord("R")):
                                    target_rect, distractor_rects = self._new_rects()
                                elif k in (ord("n"), ord("N")):
                                    self.range_tier = max(0, self.range_tier - 1)
                                    target_rect, distractor_rects = self._new_rects()
                                elif k in (ord("f"), ord("F")):
                                    self.range_tier = min(MAX_RANGE_TIER, self.range_tier + 1)
                                    target_rect, distractor_rects = self._new_rects()
                                elif k == ord("["):
                                    self.box_scale = max(0.5, self.box_scale * 0.85)
                                    target_rect, distractor_rects = self._new_rects()
                                elif k == ord("]"):
                                    self.box_scale = min(2.2, self.box_scale / 0.85)
                                    target_rect, distractor_rects = self._new_rects()
                                elif k in (ord("i"), ord("I")):
                                    self.filter_idx = (self.filter_idx + 1) % len(FILTERS)
                                    self.eval_code = self._build_eval_code()
                                    restart_preview = True
                                    break
                                elif k in (ord("e"), ord("E")):
                                    self.exp_idx = (self.exp_idx + 1) % len(EXPOSURE_PRESETS_US)
                                    self.exposure_us = EXPOSURE_PRESETS_US[self.exp_idx]
                                    self.eval_code = self._build_eval_code()
                                    restart_preview = True
                                    break
                                elif k in (ord("g"), ord("G")):
                                    self.extra_gain_db = 6.0 if self.extra_gain_db == 0.0 else 0.0
                                    self.eval_code = self._build_eval_code()
                                    restart_preview = True
                                    break
                                elif k in (ord("+"), ord("=")):
                                    self.num_distractors = min(6, self.num_distractors + 1)
                                    target_rect, distractor_rects = self._new_rects()
                                elif k in (ord("-"), ord("_")):
                                    self.num_distractors = max(0, self.num_distractors - 1)
                                    target_rect, distractor_rects = self._new_rects()
                        finally:
                            prev_thread.stop()
                            prev_thread.join(timeout=6.0)
                            time.sleep(0.15)

                if not proceed or quit_now:
                    break

                # Sub-state B: Pure 100-frame evaluation (no JPEG stream)
                if not headless and last_preview is not None:
                    eval_disp = self._draw_overlay(
                        last_preview, target_rect, distractor_rects, f"B: EVALUATING {self.args.frames} FRAMES..."
                    )
                    cv2.imshow(WIN, eval_disp)
                    cv2.waitKey(1)

                print(f"[physical] Round {rounds_done+1} (tier={self.range_tier}): evaluating {self.args.frames} frames...", flush=True)
                if self.args.mock:
                    res = self._run_substate_b_mock(target_rect, distractor_rects)
                else:
                    res = self._run_substate_b_usb(target_rect, distractor_rects)

                res["round"] = rounds_done + 1
                res["range_tier"] = self.range_tier
                res["target_rect"] = list(target_rect)
                res["distractor_rects"] = [list(d) for d in distractor_rects]
                self.last_result = res
                self.history.append(res)

                self._adapt_range_from_result(res, last_preview, target_rect, distractor_rects)
                print(
                    f"[physical] Round {rounds_done+1} result: Recall={res['recall']*100:.1f}%, "
                    f"IoU={res['iou']:.3f}, Err={res['centroid_err_px']:.1f}px, "
                    f"FPR={res['fpr']*100:.1f}% (dist_hits={res['distractor_hits']}), "
                    f"FPS={res['fps']:.1f}, Fitness={res['fitness']:.2f} | {self.advice_banner}",
                    flush=True,
                )
                rounds_done += 1
        finally:
            if not headless:
                cv2.destroyAllWindows()
            if self.history:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_path = DEFAULT_LOG_DIR / f"physical_eval_{'mock' if self.args.mock else 'usb'}_{ts}.json"
                log_path.write_text(json.dumps({
                    "mock": self.args.mock,
                    "script": self.args.script,
                    "max_detectable_tier": self.max_detectable_tier,
                    "min_failed_tier": self.min_failed_tier,
                    "rounds": self.history,
                }, indent=2) + "\n")
                print(f"[physical] Saved evaluation report -> {log_path}")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT), help="OpenMV firmware script to evaluate")
    ap.add_argument("--intrinsics", default=str(DEFAULT_INTRINSICS_PATH))
    ap.add_argument("--extrinsics", default=str(DEFAULT_EXTRINSICS_PATH))
    ap.add_argument("--rotate", choices=["cw", "ccw", "none"], default=None)
    ap.add_argument("--distractors", type=int, default=2, help="number of black adversarial distractor boxes")
    ap.add_argument("--frames", type=int, default=100, help="frames per Sub-state B evaluation")
    ap.add_argument("--rounds", type=int, default=0, help="number of rounds (0 = interactive until Q)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--mock", action="store_true", help="virtual floor scene (no hardware)")
    ap.add_argument("--headless", action="store_true", help="no GUI window (only with --mock)")
    ap.add_argument("--auto", action="store_true", help="auto-trigger SPACE without waiting for key")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--filter", choices=list(FILTERS), default="none", help="image filter for low-light/noise")
    ap.add_argument("--exposure-us", type=int, default=0, help="0=auto(+low-light boost), >0=manual exposure us")
    ap.add_argument("--extra-gain-db", type=float, default=0.0, help="manual +dB ISO gain boost after auto lock")
    ap.add_argument("--box-scale", type=float, default=1.0, help="initial box size multiplier")
    ap.add_argument("--agentic", action="store_true", help="enable closed-loop Agentic AI firmware tuning on failed rounds")
    ap.add_argument("--agent-backend", choices=["auto", "heuristic", "llm"], default="auto")
    ap.add_argument("--no-promote", action="store_true", help="do not overwrite deployed_main.py during agentic tuning")
    args = ap.parse_args()
    if args.headless and not args.mock:
        ap.error("--headless requires --mock")
    if args.headless and not args.rounds:
        args.rounds = 3
    return PhysicalGuidedSession(args).run()


if __name__ == "__main__":
    sys.exit(main())
