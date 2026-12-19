#!/usr/bin/env python3
"""Live HITL Face Detection Viewer & Benchmark Tool for OpenMV Cam H7 Plus (Hito 3).

Runs ``openmv_firmware/deployed_main.py`` on the real OpenMV Cam H7 Plus over USB
(or ``--mock`` offline) in either:
  1. Interactive live preview mode (default):
     - Streams preview frames (``FRAME:...``) + ``TELEMETRY:...`` JSON lines.
     - Displays an OpenCV window with face boxes, target placement guide, FPS,
       brightness/exposure indicator, and live keyboard toggles:
         [r] cycle rotation mode (none -> ccw -> cw -> 180)
         [f] cycle image filter (none -> clahe -> histeq -> gaussian)
         [b] run a 100-frame pure-telemetry benchmark (no JPEG overhead)
         [s] save snapshot + telemetry JSON to evaluation/logs/
         [q] / [ESC] quit cleanly
  2. Benchmark mode (``--benchmark``):
     - Runs pure ``TELEMETRY:`` mode (``STREAM_PREVIEW=False``) for ``--frames`` frames,
       measures sustained FPS, detection rate, jitter, and memory stability, and writes
       a report JSON to ``evaluation/logs/face_bench_*.json``.

Usage
-----
  venv/bin/python evaluation/face_live_viewer.py
  venv/bin/python evaluation/face_live_viewer.py --rotate-mode none --filter clahe
  venv/bin/python evaluation/face_live_viewer.py --benchmark --frames 100
  venv/bin/python evaluation/face_live_viewer.py --benchmark --mock --frames 30
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("DISPLAY", ":0.0")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import TelemetryRecord  # noqa: E402
from evaluation.mock_openmv import run_mock_script  # noqa: E402
from evaluation.openmv_runner import DEFAULT_LOG_DIR, parse_telemetry_line  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "deployed_main.py"
WIN_NAME = "FACE-EDGE-FORGE Live HITL Viewer"

ROTATE_MODES = ("180", "none", "ccw", "cw")
FILTER_MODES = ("auto", "histeq", "clahe", "none", "gaussian")
FRAMESIZE_MODES = ("AUTO_ZOOM", "QVGA", "VGA_ZOOM", "HQVGA")
FOCAL_PX_QVGA = 318.3  # calibrated fx/fy mean from config/camera_intrinsics.json
AVG_FACE_WIDTH_CM = 16.0


def _est_distance_cm(bbox_w: float, framesize: str, mode: str = "wide") -> Optional[float]:
    if bbox_w <= 1.0:
        return None
    if framesize == "VGA_ZOOM" or mode == "zoom":
        f_px = FOCAL_PX_QVGA * 2.0
    elif framesize == "HQVGA":
        f_px = FOCAL_PX_QVGA * 0.75
    else:
        f_px = FOCAL_PX_QVGA
    return round((f_px * AVG_FACE_WIDTH_CM) / bbox_w, 1)


def _play_beep(freq_hz: int = 880, duration_ms: int = 160) -> None:
    """Emit a brief non-blocking audio cue (readable across the room)."""
    sys.stdout.write("\a")
    sys.stdout.flush()
    player = shutil.which("paplay") or shutil.which("aplay")
    if not player:
        return

    def _run() -> None:
        try:
            sr = 22050
            n = int(sr * duration_ms / 1000.0)
            t = np.linspace(0, duration_ms / 1000.0, n, endpoint=False)
            env = np.minimum(1.0, np.minimum(t * 40.0, (duration_ms / 1000.0 - t) * 40.0))
            samples = (np.sin(2.0 * math.pi * freq_hz * t) * env * 14000).astype(np.int16)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                with wave.open(tmp.name, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(samples.tobytes())
                subprocess.run([player, tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def _parse_frame_line(line: str) -> Optional[Tuple[int, int, int, np.ndarray]]:
    if not line.startswith("FRAME:"):
        return None
    parts = line.split(":", 4)
    if len(parts) != 5:
        return None
    try:
        w, h, mean_l = int(parts[1]), int(parts[2]), int(parts[3])
        raw = base64.b64decode(parts[4])
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return w, h, mean_l, img
    except Exception:
        return None


def _lighting_status(mean_l: int, gray_img: np.ndarray) -> Tuple[str, Tuple[int, int, int]]:
    pct_sat = float(np.mean(gray_img >= 245))
    pct_dark = float(np.mean(gray_img <= 20))
    if pct_sat > 0.18 and pct_dark > 0.25:
        return "BACKLIGHT! Move away from window", (0, 80, 255)
    if mean_l < 55:
        return "LOW LIGHT (try front lamp or [f] clahe)", (0, 180, 255)
    if mean_l > 210:
        return "OVEREXPOSED (reduce direct glare)", (0, 140, 255)
    return "LIGHTING OK", (0, 220, 80)


def _set_fullscreen(win_name: str, enabled: bool) -> None:
    cv2.setWindowProperty(
        win_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL,
    )


def _draw_overlay(
    frame_bgr: np.ndarray,
    rec: Optional[TelemetryRecord],
    mean_l: int,
    rotate_mode: str,
    img_filter: str,
    framesize: str,
    banner_title: str = "",
    banner_sub: str = "",
    countdown_s: Optional[int] = None,
) -> np.ndarray:
    scale = 2
    canvas = cv2.resize(frame_bgr, (frame_bgr.shape[1] * scale, frame_bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    h, w = canvas.shape[:2]

    # Ideal face placement oval guide (center 35-55% width)
    cx_g, cy_g = w // 2, int(h * 0.48)
    rx_g, ry_g = int(w * 0.19), int(h * 0.28)
    cv2.ellipse(canvas, (cx_g, cy_g), (rx_g, ry_g), 0, 0, 360, (180, 180, 60), 1, cv2.LINE_AA)

    if rec is not None and rec.motion is not None:
        mx, my, mw, mh = [int(v * scale) for v in rec.motion]
        cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), (255, 220, 0), 2)
        cv2.putText(canvas, "MOTION", (mx, max(70, my - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)

    if rec is not None and rec.detected:
        for f in rec.faces:
            fx, fy, fw, fh = [int(round(v * scale)) for v in f[:4]]
            cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (255, 220, 0), 1)
        bx, by, bw, bh = [int(v * scale) for v in rec.bbox]
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.drawMarker(canvas, (rec.cx * scale, rec.cy * scale), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)

    # Mini-map showing active 2x VGA zoom window inside 640x480 full FOV
    if rec is not None and rec.mode == "zoom" and rec.zoom is not None:
        mm_w, mm_h = 80, 60
        mm_x, mm_y = w - mm_w - 10, 64
        cv2.rectangle(canvas, (mm_x, mm_y), (mm_x + mm_w, mm_y + mm_h), (25, 25, 25), -1)
        cv2.rectangle(canvas, (mm_x, mm_y), (mm_x + mm_w, mm_y + mm_h), (160, 160, 160), 1)
        zx = mm_x + int(rec.zoom[0] * mm_w / 640)
        zy = mm_y + int(rec.zoom[1] * mm_h / 480)
        zw = int(rec.zoom[2] * mm_w / 640)
        zh = int(rec.zoom[3] * mm_h / 480)
        cv2.rectangle(canvas, (zx, zy), (zx + zw, zy + zh), (0, 255, 255), 2)
        cv2.putText(canvas, "2x ZOOM", (mm_x + 6, mm_y + mm_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    light_msg, light_col = _lighting_status(mean_l, gray)

    fps_txt = f"{rec.fps:.1f}" if rec else "--"
    cur_mode = rec.mode if rec is not None else "wide"
    if rec and rec.detected:
        dist_cm = _est_distance_cm(float(rec.bbox[2]), framesize, mode=cur_mode)
        dist_s = f" ~{dist_cm:.0f}cm" if (dist_cm is not None and cur_mode != "fomo") else ""
        tag = "FOMO FACE" if cur_mode == "fomo" else ("ZOOM FACE" if cur_mode == "zoom" else "FACE")
        det_txt = f"{tag} x{len(rec.faces)} (c={rec.conf:.2f}){dist_s}"
    elif rec and rec.motion is not None:
        det_txt = "MOTION -> ZOOMING"
    elif cur_mode == "zoom":
        det_txt = "ZOOM 2x SCANNING"
    elif cur_mode == "fomo":
        det_txt = "FOMO SCANNING"
    else:
        det_txt = "SCANNING"
    det_col = (0, 255, 0) if (rec and rec.detected) else ((0, 255, 255) if cur_mode == "zoom" else (80, 120, 255))

    cv2.rectangle(canvas, (0, 0), (w, 56), (20, 20, 20), -1)
    cv2.putText(canvas, f"{det_txt} | FPS: {fps_txt} | {framesize} rot={rotate_mode} flt={img_filter}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, det_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"L_mean={mean_l} | {light_msg}",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, light_col, 1, cv2.LINE_AA)

    if banner_title:
        cv2.rectangle(canvas, (16, 66), (w - 16, 134), (25, 25, 25), -1)
        cv2.rectangle(canvas, (16, 66), (w - 16, 134), (0, 220, 255), 2)
        cv2.putText(canvas, banner_title, (28, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
        if banner_sub:
            cv2.putText(canvas, banner_sub, (28, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    if countdown_s is not None:
        txt = str(max(0, countdown_s))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 6)
        cx_t, cy_t = (w - tw) // 2, (h + th) // 2 + 20
        cv2.putText(canvas, txt, (cx_t, cy_t), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 0, 0), 10, cv2.LINE_AA)
        cv2.putText(canvas, txt, (cx_t, cy_t), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 255, 255), 6, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, h - 24), (w, h), (20, 20, 20), -1)
    cv2.putText(canvas, "[a] auto [b] bench [z] zoom [w] fullscr [r] rot [f] flt [s] snap [q] quit",
                (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def run_benchmark(
    script_path: Path,
    frames: int = 100,
    rotate_mode: str = "180",
    framesize: str = "QVGA",
    img_filter: str = "auto",
    port: Optional[str] = None,
    mock: bool = False,
) -> dict:
    code = script_path.read_text()
    patched = patch_constants(
        code,
        ROTATE_MODE=rotate_mode,
        FRAMESIZE=framesize,
        IMAGE_FILTER=img_filter,
        STREAM_PREVIEW=False,
        MAX_FRAMES=frames,
        MAX_DURATION_MS=0,
    )

    records: List[TelemetryRecord] = []
    errors: List[str] = []
    t_start = time.monotonic()

    if mock:
        cam_w, cam_h = (240, 160) if framesize == "HQVGA" else (320, 240)
        if rotate_mode in ("cw", "ccw"):
            cam_w, cam_h = cam_h, cam_w
        blank = np.full((cam_h, cam_w, 3), 110, dtype=np.uint8)

        def next_frame():
            return blank.copy(), None

        res = run_mock_script(patched, next_frame, max_snapshots=frames + 2, rotate_cw_expected=(rotate_mode == "cw"))
        if res.crashed:
            errors.append(res.error)
        for _, ln in res.telemetry_pairs[:frames]:
            rec = parse_telemetry_line(ln)
            if rec is not None:
                records.append(rec)
    else:
        # Let script exit naturally after MAX_FRAMES (clean \x04\x04>, zero async Ctrl-C!)
        with OpenMVLink(port=port) as cam:
            for ln in cam.run_script(patched, timeout=max(20.0, frames * 0.25)):
                if not ln:
                    continue
                rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                if rec is not None:
                    records.append(rec)

    elapsed = time.monotonic() - t_start
    fps_vals = [r.fps for r in records if r.fps > 0]
    det_count = sum(1 for r in records if r.detected)
    det_rate = (det_count / len(records)) if records else 0.0

    # Centroid frame-to-frame jitter and face size / distance estimate
    steps: List[float] = []
    for a, b in zip(records, records[1:]):
        if a.detected and b.detected:
            steps.append(float(np.hypot(b.cx - a.cx, b.cy - a.cy)))
    det_recs = [r for r in records if r.detected and len(r.bbox) == 4 and r.bbox[2] > 0]
    mean_w = round(float(np.mean([r.bbox[2] for r in det_recs])), 1) if det_recs else 0.0
    mean_h = round(float(np.mean([r.bbox[3] for r in det_recs])), 1) if det_recs else 0.0
    dists = [d for d in (_est_distance_cm(float(r.bbox[2]), framesize, mode=r.mode) for r in det_recs) if d is not None]
    est_dist = round(float(np.mean(dists)), 1) if dists else None
    zoom_frames = sum(1 for r in records if r.mode == "zoom")
    motion_frames = sum(1 for r in records if r.motion is not None)

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script": str(script_path),
        "mock": mock,
        "rotate_mode": rotate_mode,
        "framesize": framesize,
        "image_filter": img_filter,
        "frames_collected": len(records),
        "elapsed_s": round(elapsed, 2),
        "mean_fps": round(float(np.mean(fps_vals)), 2) if fps_vals else 0.0,
        "min_fps": round(float(np.min(fps_vals)), 2) if fps_vals else 0.0,
        "max_fps": round(float(np.max(fps_vals)), 2) if fps_vals else 0.0,
        "detection_rate": round(det_rate, 4),
        "detected_frames": det_count,
        "zoom_frames": zoom_frames,
        "motion_frames": motion_frames,
        "mean_jitter_px": round(float(np.mean(steps)), 2) if steps else 0.0,
        "mean_bbox_wh": [mean_w, mean_h],
        "est_dist_cm": est_dist,
        "errors": errors,
    }

    DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DEFAULT_LOG_DIR / f"face_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path.write_text(json.dumps(summary, indent=2) + "\n")
    summary["log_path"] = str(log_path)
    return summary


def run_auto_rounds(
    script_path: Path,
    rounds: int = 4,
    countdown_s: int = 6,
    frames_per_round: int = 100,
    rotate_mode: str = "180",
    framesize: str = "AUTO_ZOOM",
    img_filter: str = "auto",
    port: Optional[str] = None,
    mock: bool = False,
    fullscreen: bool = False,
) -> dict:
    """Hands-free timed multi-round evaluation with visual countdown & audio cues."""
    base_code = script_path.read_text()
    round_results: List[dict] = []
    use_gui = not mock and bool(os.environ.get("DISPLAY"))
    is_fs = fullscreen
    if use_gui:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        _set_fullscreen(WIN_NAME, is_fs)

    last_summary_str = "Step back and look at the camera!"
    try:
        for r_idx in range(1, rounds + 1):
            print(f"[auto] Round {r_idx}/{rounds}: positioning countdown ({countdown_s}s)...", flush=True)
            if use_gui:
                patched_prev = patch_constants(
                    base_code,
                    ROTATE_MODE=rotate_mode,
                    FRAMESIZE=framesize,
                    IMAGE_FILTER=img_filter,
                    STREAM_PREVIEW=True,
                    PREVIEW_EVERY=2,
                    PREVIEW_QUALITY=45,
                    MAX_FRAMES=0,
                    MAX_DURATION_MS=int(countdown_s * 1000),
                )
                last_rec: Optional[TelemetryRecord] = None
                last_frame: Optional[np.ndarray] = None
                last_mean = 0
                t_end = time.monotonic() + countdown_s
                last_beep_sec = -1

                with OpenMVLink(port=port) as cam:
                    cam.start_script(patched_prev)
                    # Wait for natural clean exit from MAX_DURATION_MS (no async Ctrl-C!)
                    for ln in cam.lines(timeout=countdown_s + 5.0):
                        rem = t_end - time.monotonic()
                        rem_i = max(0, int(math.ceil(rem)))
                        if rem_i in (3, 2, 1) and rem_i != last_beep_sec:
                            last_beep_sec = rem_i
                            _play_beep(660, 110)

                        if ln.startswith("TELEMETRY:"):
                            rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                            if rec is not None:
                                last_rec = rec
                        elif ln.startswith("FRAME:"):
                            parsed = _parse_frame_line(ln)
                            if parsed is not None:
                                _, _, last_mean, last_frame = parsed

                        if last_frame is not None:
                            vis = _draw_overlay(
                                last_frame,
                                last_rec,
                                last_mean,
                                rotate_mode,
                                img_filter,
                                framesize,
                                banner_title=f"ROUND {r_idx}/{rounds} — GET IN POSITION",
                                banner_sub=last_summary_str,
                                countdown_s=rem_i,
                            )
                            cv2.imshow(WIN_NAME, vis)

                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            print("[auto] Cancelled by user.")
                            return {"rounds": round_results, "cancelled": True}
                        elif key == ord("w"):
                            is_fs = not is_fs
                            _set_fullscreen(WIN_NAME, is_fs)
            elif not mock and countdown_s > 0:
                for sec in range(countdown_s, 0, -1):
                    if sec <= 3:
                        _play_beep(660, 110)
                    time.sleep(1.0)

            # High start beep -> hold still while pure TELEMETRY benchmark runs!
            if not mock:
                _play_beep(1040, 220)
            if use_gui:
                # Show "MEASURING..." freeze banner while benchmark runs
                blank = np.full((480, 640, 3), 24, dtype=np.uint8)
                cv2.putText(blank, f"ROUND {r_idx}/{rounds}: MEASURING {frames_per_round} FRAMES...",
                            (34, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 120), 2, cv2.LINE_AA)
                cv2.putText(blank, "HOLD STILL — LOOK AT CAMERA",
                            (110, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
                cv2.imshow(WIN_NAME, blank)
                cv2.waitKey(1)

            res = run_benchmark(
                script_path=script_path,
                frames=frames_per_round,
                rotate_mode=rotate_mode,
                framesize=framesize,
                img_filter=img_filter,
                port=port,
                mock=mock,
            )
            res["round"] = r_idx
            round_results.append(res)
            dist_txt = f"~{res['est_dist_cm']:.0f}cm" if res.get("est_dist_cm") else "N/A"
            last_summary_str = (
                f"Last R{r_idx}: Recall={res['detection_rate']*100:.0f}% | "
                f"{res['mean_fps']:.1f} FPS | dist={dist_txt} | jit={res['mean_jitter_px']:.1f}px"
            )
            print(f"[auto] {last_summary_str}", flush=True)
            if not mock:
                _play_beep(880, 110)
                time.sleep(0.14)
                _play_beep(1175, 150)
    finally:
        if use_gui:
            cv2.destroyAllWindows()

    session = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script": str(script_path),
        "mock": mock,
        "rotate_mode": rotate_mode,
        "framesize": framesize,
        "image_filter": img_filter,
        "rounds_requested": rounds,
        "rounds_completed": len(round_results),
        "rounds": round_results,
    }
    DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    sess_path = DEFAULT_LOG_DIR / f"face_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    sess_path.write_text(json.dumps(session, indent=2) + "\n")
    session["log_path"] = str(sess_path)
    return session


def run_live_viewer(
    script_path: Path,
    rotate_mode: str = "180",
    framesize: str = "AUTO_ZOOM",
    img_filter: str = "auto",
    port: Optional[str] = None,
    auto_rounds: int = 4,
    countdown_s: int = 6,
    bench_frames: int = 100,
    fullscreen: bool = False,
) -> int:
    rot_idx = ROTATE_MODES.index(rotate_mode) if rotate_mode in ROTATE_MODES else 0
    flt_idx = FILTER_MODES.index(img_filter) if img_filter in FILTER_MODES else 0
    fs_idx = FRAMESIZE_MODES.index(framesize) if framesize in FRAMESIZE_MODES else 0
    is_fs = fullscreen

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    _set_fullscreen(WIN_NAME, is_fs)
    base_code = script_path.read_text()

    try:
        while True:
            cur_rot = ROTATE_MODES[rot_idx]
            cur_flt = FILTER_MODES[flt_idx]
            cur_fs = FRAMESIZE_MODES[fs_idx]
            patched = patch_constants(
                base_code,
                ROTATE_MODE=cur_rot,
                FRAMESIZE=cur_fs,
                IMAGE_FILTER=cur_flt,
                STREAM_PREVIEW=True,
                PREVIEW_EVERY=2,
                PREVIEW_QUALITY=45,
            )

            last_rec: Optional[TelemetryRecord] = None
            last_frame: Optional[np.ndarray] = None
            last_mean = 0
            restart = False
            do_bench = False
            do_auto = False

            with OpenMVLink(port=port) as cam:
                cam.start_script(patched)
                for ln in cam.lines():
                    if ln.startswith("TELEMETRY:"):
                        rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                        if rec is not None:
                            last_rec = rec
                    elif ln.startswith("FRAME:"):
                        parsed = _parse_frame_line(ln)
                        if parsed is not None:
                            _, _, last_mean, last_frame = parsed

                    if last_frame is not None:
                        vis = _draw_overlay(last_frame, last_rec, last_mean, cur_rot, cur_flt, cur_fs)
                        cv2.imshow(WIN_NAME, vis)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return 0
                    elif key == ord("r"):
                        rot_idx = (rot_idx + 1) % len(ROTATE_MODES)
                        restart = True
                        break
                    elif key == ord("f"):
                        flt_idx = (flt_idx + 1) % len(FILTER_MODES)
                        restart = True
                        break
                    elif key == ord("z"):
                        fs_idx = (fs_idx + 1) % len(FRAMESIZE_MODES)
                        restart = True
                        break
                    elif key == ord("w"):
                        is_fs = not is_fs
                        _set_fullscreen(WIN_NAME, is_fs)
                    elif key == ord("b"):
                        do_bench = True
                        break
                    elif key == ord("a"):
                        do_auto = True
                        break
                    elif key == ord("s") and last_frame is not None:
                        DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        img_p = DEFAULT_LOG_DIR / f"face_snap_{ts}.png"
                        cv2.imwrite(str(img_p), last_frame)
                        print(f"[viewer] Saved snapshot -> {img_p} | telemetry={last_rec.model_dump() if last_rec else None}")

            if do_auto:
                sess = run_auto_rounds(
                    script_path=script_path,
                    rounds=auto_rounds,
                    countdown_s=countdown_s,
                    frames_per_round=bench_frames,
                    rotate_mode=cur_rot,
                    framesize=cur_fs,
                    img_filter=cur_flt,
                    port=port,
                    mock=False,
                    fullscreen=is_fs,
                )
                print(json.dumps(sess, indent=2))
                cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
                _set_fullscreen(WIN_NAME, is_fs)
            elif do_bench:
                print(f"[viewer] Running {bench_frames}-frame pure-TELEMETRY benchmark...")
                res = run_benchmark(
                    script_path,
                    frames=bench_frames,
                    rotate_mode=cur_rot,
                    framesize=cur_fs,
                    img_filter=cur_flt,
                    port=port,
                )
                print(json.dumps(res, indent=2))
            elif not restart:
                break
    finally:
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--rotate-mode", default="180", choices=list(ROTATE_MODES))
    ap.add_argument("--framesize", default="AUTO_ZOOM", choices=list(FRAMESIZE_MODES))
    ap.add_argument("--filter", default="auto", choices=list(FILTER_MODES))
    ap.add_argument("--port", default=None)
    ap.add_argument("--benchmark", action="store_true", help="Run pure-TELEMETRY benchmark without GUI")
    ap.add_argument("--auto-rounds", type=int, default=0, help="Run N hands-free timed rounds with countdown & audio cues")
    ap.add_argument("--countdown", type=int, default=6, help="Seconds to reposition before each auto-round")
    ap.add_argument("--frames", type=int, default=100, help="Frames per benchmark / auto-round")
    ap.add_argument("--fullscreen", action="store_true", help="Start viewer in fullscreen mode (toggle with [w])")
    ap.add_argument("--mock", action="store_true", help="Run --benchmark or --auto-rounds offline via mock_openmv")
    args = ap.parse_args()

    script_path = Path(args.script)
    if args.auto_rounds > 0:
        sess = run_auto_rounds(
            script_path=script_path,
            rounds=args.auto_rounds,
            countdown_s=args.countdown,
            frames_per_round=args.frames,
            rotate_mode=args.rotate_mode,
            framesize=args.framesize,
            img_filter=args.filter,
            port=args.port,
            mock=args.mock,
            fullscreen=args.fullscreen,
        )
        print(json.dumps(sess, indent=2))
        return 0

    if args.benchmark:
        res = run_benchmark(
            script_path=script_path,
            frames=args.frames,
            rotate_mode=args.rotate_mode,
            framesize=args.framesize,
            img_filter=args.filter,
            port=args.port,
            mock=args.mock,
        )
        print(json.dumps(res, indent=2))
        return 0

    try:
        return run_live_viewer(
            script_path=script_path,
            rotate_mode=args.rotate_mode,
            framesize=args.framesize,
            img_filter=args.filter,
            port=args.port,
            auto_rounds=4,
            countdown_s=args.countdown,
            bench_frames=args.frames,
            fullscreen=args.fullscreen,
        )
    except OpenMVError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
