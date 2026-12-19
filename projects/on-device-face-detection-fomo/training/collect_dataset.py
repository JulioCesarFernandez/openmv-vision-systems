#!/usr/bin/env python3
"""Hands-Free Teacher-Student Dataset Collector for Hito 4 (FOMO int8 .tflite).

Streams real GRAYSCALE QVGA frames from the connected OpenMV Cam H7 Plus
(ROTATE_MODE="180", IMAGE_FILTER="auto"), auto-labels faces in real time using
OpenCV Zoo's YuNet Teacher (``cv2.FaceDetectorYN``), and saves full 320x240 +
96x96 grayscale training samples & JSON annotations into ``training/dataset/``.

Guided hands-free capture phases (with fullscreen countdown & audio cues):
  1. Frontal (near & medium: 55-120 cm)
  2. Head yaw left/right (+-20 to +-40 deg)
  3. Head pitch down/up & partial occlusion (hand/glasses)
  4. Far distance (1.3-2.2 m)
  5. Hard negatives (step out of frame -> empty room background)

Usage
-----
  venv/bin/python training/collect_dataset.py --fullscreen
  venv/bin/python training/collect_dataset.py --fullscreen --samples-per-phase 40 --countdown 6
  venv/bin/python training/collect_dataset.py --summary
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("DISPLAY", ":0.0")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.face_live_viewer import _play_beep, _set_fullscreen  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, patch_constants  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "training" / "dataset"
DEFAULT_YUNET_PATH = PROJECT_ROOT / "config" / "models" / "face_detection_yunet.onnx"
WIN_NAME = "FACE-EDGE-FORGE Hito 4 — Dataset Collector"

PHASES: List[Tuple[str, str, bool]] = [
    ("frontal", "FRONTAL (60-110 cm): look straight, move slightly", True),
    ("yaw", "SIDE ANGLES (+-20 to +-40 deg): turn head left & right", True),
    ("pitch_occ", "LOOK DOWN / OCCLUSION: look at keyboard, chin/hand near face", True),
    ("far", "FAR DISTANCE (1.3-2.2 m): step back & face camera", True),
    ("negatives", "EMPTY ROOM (NEGATIVES): step completely out of frame!", False),
]

STREAM_SCRIPT = r'''
import sensor, time, ubinascii

ROTATE_MODE = "180"
IMAGE_FILTER = "auto"
PREVIEW_QUALITY = 72

sensor.reset()
sensor.set_pixformat(sensor.GRAYSCALE)
sensor.set_framesize(sensor.QVGA)
if ROTATE_MODE == "cw":
    sensor.set_transpose(True); sensor.set_hmirror(True); sensor.set_vflip(False)
elif ROTATE_MODE == "ccw":
    sensor.set_transpose(True); sensor.set_hmirror(False); sensor.set_vflip(True)
elif ROTATE_MODE == "180":
    sensor.set_transpose(False); sensor.set_hmirror(True); sensor.set_vflip(True)
else:
    sensor.set_transpose(False); sensor.set_hmirror(False); sensor.set_vflip(False)

sensor.set_brightness(1)
sensor.set_contrast(1)
sensor.skip_frames(time=900)
_im = sensor.snapshot()
if _im.get_statistics().mean() < 45:
    sensor.set_brightness(2)
    sensor.set_contrast(2)
    sensor.skip_frames(n=4)
    _im = sensor.snapshot()

W, H = _im.width(), _im.height()
_roi = (0, 0, W, H)
_eq = _im.get_statistics(roi=_roi).mean() < 55
n = 0
while True:
    img = sensor.snapshot()
    if IMAGE_FILTER == "auto":
        if n % 15 == 0:
            _eq = img.get_statistics(roi=_roi).mean() < 55
        if _eq:
            img.histeq(adaptive=False)
    elif IMAGE_FILTER == "histeq":
        img.histeq(adaptive=False)
    b64 = ubinascii.b2a_base64(img.compressed(quality=PREVIEW_QUALITY)).decode().replace("\n", "")
    print("CAP:%d:%d:%s" % (W, H, b64))
    n += 1
'''


def _load_teacher(model_path: Path, score_thresh: float = 0.58) -> cv2.FaceDetectorYN:
    if not model_path.exists():
        raise FileNotFoundError(
            f"YuNet Teacher model not found at {model_path}. "
            "Download face_detection_yunet_2023mar.onnx into config/models/face_detection_yunet.onnx."
        )
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 240), score_thresh, 0.3, 50)


def _detect_teacher_faces(teacher: cv2.FaceDetectorYN, frame_bgr: np.ndarray) -> List[Dict[str, float]]:
    h, w = frame_bgr.shape[:2]
    teacher.setInputSize((w, h))
    _, raw = teacher.detect(frame_bgr)
    out: List[Dict[str, float]] = []
    if raw is None:
        return out
    for f in raw:
        x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        score = float(f[14])
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        if bw >= 12 and bh >= 12 and 0 <= cx < w and 0 <= cy < h:
            out.append({
                "x": round(x, 1),
                "y": round(y, 1),
                "w": round(bw, 1),
                "h": round(bh, 1),
                "cx": round(cx, 1),
                "cy": round(cy, 1),
                "score": round(score, 4),
            })
    return out


def _parse_cap_line(line: str) -> Optional[np.ndarray]:
    if not line.startswith("CAP:"):
        return None
    parts = line.split(":", 3)
    if len(parts) != 4:
        return None
    try:
        arr = np.frombuffer(base64.b64decode(parts[3]), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _draw_collector_ui(
    frame_bgr: np.ndarray,
    faces: List[Dict[str, float]],
    title: str,
    subtitle: str,
    progress: str,
    countdown: Optional[int] = None,
    recording: bool = False,
) -> np.ndarray:
    scale = 2
    canvas = cv2.resize(frame_bgr, (frame_bgr.shape[1] * scale, frame_bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    h, w = canvas.shape[:2]

    for f in faces:
        x, y, bw, bh = int(f["x"] * scale), int(f["y"] * scale), int(f["w"] * scale), int(f["h"] * scale)
        cx, cy = int(f["cx"] * scale), int(f["cy"] * scale)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.circle(canvas, (cx, cy), 4, (0, 255, 255), -1)
        cv2.putText(canvas, f"{f['score']:.2f}", (x, max(62, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    bar_col = (20, 60, 20) if recording else (25, 25, 25)
    cv2.rectangle(canvas, (0, 0), (w, 64), bar_col, -1)
    cv2.putText(canvas, f"{title}  |  {progress}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)

    if countdown is not None:
        txt = str(max(0, countdown))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 6)
        cx_t, cy_t = (w - tw) // 2, (h + th) // 2 + 20
        cv2.putText(canvas, txt, (cx_t, cy_t), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 0, 0), 10, cv2.LINE_AA)
        cv2.putText(canvas, txt, (cx_t, cy_t), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 255, 255), 6, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 22), (w, h), (20, 20, 20), -1)
    cv2.putText(canvas, "[w] fullscreen   [space] skip phase   [q] quit", (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def print_dataset_summary(dataset_dir: Path) -> None:
    ann_path = dataset_dir / "annotations.jsonl"
    if not ann_path.exists():
        print(f"No dataset found at {dataset_dir}")
        return
    counts: Dict[str, int] = {}
    pos = neg = 0
    for ln in ann_path.read_text().splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        ph = rec.get("phase", "unknown")
        counts[ph] = counts.get(ph, 0) + 1
        if rec.get("faces"):
            pos += 1
        else:
            neg += 1
    print(f"Dataset summary ({dataset_dir}): total={pos + neg}, positives={pos}, negatives={neg}, by_phase={counts}")


def collect_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    yunet_path: Path = DEFAULT_YUNET_PATH,
    samples_per_phase: int = 40,
    countdown_s: int = 6,
    min_interval_s: float = 0.22,
    rotate_mode: str = "180",
    fullscreen: bool = False,
    port: Optional[str] = None,
) -> int:
    teacher = _load_teacher(yunet_path)
    img_dir = dataset_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_path = dataset_dir / "annotations.jsonl"

    script = patch_constants(STREAM_SCRIPT, ROTATE_MODE=rotate_mode, IMAGE_FILTER="auto")
    is_fs = fullscreen
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    _set_fullscreen(WIN_NAME, is_fs)

    session_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_saved = 0

    try:
        with OpenMVLink(port=port) as cam:
            cam.start_script(script)
            lines_iter = cam.lines()

            for p_idx, (phase_id, phase_desc, expect_face) in enumerate(PHASES, start=1):
                # Phase countdown (hands-free repositioning)
                t_end = time.monotonic() + countdown_s
                last_beep = -1
                skip_phase = False
                for ln in lines_iter:
                    rem = t_end - time.monotonic()
                    rem_i = max(0, int(math.ceil(rem)))
                    if rem_i in (3, 2, 1) and rem_i != last_beep:
                        last_beep = rem_i
                        _play_beep(660, 100)
                    frame = _parse_cap_line(ln)
                    if frame is not None:
                        faces = _detect_teacher_faces(teacher, frame)
                        vis = _draw_collector_ui(
                            frame, faces,
                            title=f"PHASE {p_idx}/{len(PHASES)}: {phase_id.upper()}",
                            subtitle=phase_desc,
                            progress="GET READY",
                            countdown=rem_i,
                            recording=False,
                        )
                        cv2.imshow(WIN_NAME, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return 0
                    elif key == ord("w"):
                        is_fs = not is_fs
                        _set_fullscreen(WIN_NAME, is_fs)
                    elif key == ord(" "):
                        skip_phase = True
                        break
                    if rem <= 0.0:
                        break

                if skip_phase:
                    continue

                _play_beep(1040, 200)
                saved_in_phase = 0
                last_save_t = 0.0

                with ann_path.open("a") as af:
                    for ln in lines_iter:
                        frame = _parse_cap_line(ln)
                        if frame is not None:
                            faces = _detect_teacher_faces(teacher, frame)
                            now = time.monotonic()
                            valid_sample = (len(faces) > 0) if expect_face else (len(faces) == 0)
                            if valid_sample and (now - last_save_t) >= min_interval_s:
                                fname = f"{session_tag}_{phase_id}_{saved_in_phase:04d}.png"
                                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                cv2.imwrite(str(img_dir / fname), gray)
                                rec = {
                                    "file": f"images/{fname}",
                                    "width": int(gray.shape[1]),
                                    "height": int(gray.shape[0]),
                                    "phase": phase_id,
                                    "expect_face": expect_face,
                                    "faces": faces if expect_face else [],
                                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                                }
                                af.write(json.dumps(rec) + "\n")
                                af.flush()
                                saved_in_phase += 1
                                total_saved += 1
                                last_save_t = now

                            vis = _draw_collector_ui(
                                frame, faces,
                                title=f"REC {p_idx}/{len(PHASES)}: {phase_id.upper()}",
                                subtitle=phase_desc,
                                progress=f"{saved_in_phase}/{samples_per_phase}",
                                recording=True,
                            )
                            cv2.imshow(WIN_NAME, vis)

                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            return 0
                        elif key == ord("w"):
                            is_fs = not is_fs
                            _set_fullscreen(WIN_NAME, is_fs)
                        elif key == ord(" "):
                            break
                        if saved_in_phase >= samples_per_phase:
                            break

                _play_beep(880, 110)
                time.sleep(0.14)
                _play_beep(1175, 160)
                print(f"[collect] Phase '{phase_id}' complete: {saved_in_phase} samples saved.")
    except OpenMVError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()

    print(f"[collect] Session finished: +{total_saved} samples.")
    print_dataset_summary(dataset_dir)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--yunet", default=str(DEFAULT_YUNET_PATH))
    ap.add_argument("--samples-per-phase", type=int, default=40)
    ap.add_argument("--countdown", type=int, default=6)
    ap.add_argument("--interval", type=float, default=0.22)
    ap.add_argument("--rotate-mode", default="180", choices=["180", "none", "ccw", "cw"])
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--summary", action="store_true", help="Show current dataset statistics and exit")
    args = ap.parse_args()

    ds_dir = Path(args.dataset_dir)
    if args.summary:
        print_dataset_summary(ds_dir)
        return 0

    return collect_dataset(
        dataset_dir=ds_dir,
        yunet_path=Path(args.yunet),
        samples_per_phase=args.samples_per_phase,
        countdown_s=args.countdown,
        min_interval_s=args.interval,
        rotate_mode=args.rotate_mode,
        fullscreen=args.fullscreen,
        port=args.port,
    )


if __name__ == "__main__":
    sys.exit(main())
