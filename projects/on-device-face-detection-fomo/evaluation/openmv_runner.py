"""OpenMV Cam H7 Plus candidate runner and closed-loop HIL evaluator (Step 2).

Executes a candidate MicroPython script across the 5 SAR curriculum levels
(either on the real OpenMV Cam H7 Plus over USB raw REPL, or offline via
``--mock`` using homography-warped 240x320 frames), parses ``TELEMETRY:`` lines,
projects Ground Truth via homography, and returns an ``EvaluationReport``.

Usage
-----
  venv/bin/python evaluation/openmv_runner.py --script openmv_firmware/base_template.py --mock
  venv/bin/python evaluation/openmv_runner.py --script openmv_firmware/base_template.py --levels 1 2 3 4 5 --frames 60
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.fov_config import DEFAULT_FOV_PATH, FovCalibration  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    EvaluationReport,
    LevelMetrics,
    TelemetryRecord,
    aggregate_report,
    score_level,
)
from evaluation.mock_openmv import run_mock_script  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402
try:
    from sar_simulator.env_generator import FrameGroundTruth, SAREnvironmentGenerator  # noqa: E402
except ImportError:
    from evaluation.metrics import FrameGroundTruth  # noqa: E402
    SAREnvironmentGenerator = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "evaluation" / "logs"


def parse_telemetry_line(line: str, t_recv: float = 0.0) -> Optional[TelemetryRecord]:
    if not line.startswith("TELEMETRY:"):
        return None
    try:
        payload = json.loads(line[10:].strip())
        raw_faces = payload.get("faces", [])
        faces: List[List[float]] = []
        if isinstance(raw_faces, list):
            for f in raw_faces:
                if isinstance(f, (list, tuple)) and len(f) >= 4:
                    faces.append([float(v) for v in f[:5]])
        raw_zoom = payload.get("zoom")
        zoom = [int(v) for v in raw_zoom[:4]] if isinstance(raw_zoom, list) and len(raw_zoom) >= 4 else None
        raw_motion = payload.get("motion")
        motion = [int(v) for v in raw_motion[:4]] if isinstance(raw_motion, list) and len(raw_motion) >= 4 else None
        return TelemetryRecord(
            fps=float(payload.get("fps", 0.0)),
            detected=bool(payload.get("detected", False)),
            cx=int(payload.get("cx", -1)),
            cy=int(payload.get("cy", -1)),
            bbox=[int(v) for v in payload.get("bbox", [0, 0, 0, 0])][:4],
            conf=float(payload.get("conf", 0.0)),
            faces=faces,
            mode=str(payload.get("mode", "wide")),
            zoom=zoom,
            motion=motion,
            x_cm=None if payload.get("x_cm") is None else float(payload["x_cm"]),
            y_cm=None if payload.get("y_cm") is None else float(payload["y_cm"]),
            t_recv=t_recv,
        )
    except (ValueError, TypeError, KeyError):
        return None


# ------------------------------------------------------------------------ mock
def _warp_screen_to_mock_cam(
    screen_bgr: np.ndarray,
    H_screen_to_cam: np.ndarray,
    cam_w: int,
    cam_h: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Emulate physical monitor->OV5640 optics via homography warp + mild blur/noise."""
    s = 0.5
    small = cv2.resize(screen_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    Hs = H_screen_to_cam @ np.diag([1.0 / s, 1.0 / s, 1.0])
    cam = cv2.warpPerspective(small, Hs, (cam_w, cam_h), flags=cv2.INTER_LINEAR, borderValue=(12, 12, 12))
    cam = cv2.GaussianBlur(cam, (3, 3), 0.6)
    noise = np.empty_like(cam, dtype=np.int16)
    cv2.randn(noise, (0, 0, 0), (2.2, 2.2, 2.2))
    # Slight monitor-capture contrast compression & ambient offset
    cam = cv2.convertScaleAbs(cam, alpha=0.92, beta=6)
    return cv2.add(cam, noise, dtype=cv2.CV_8U)


def evaluate_level_mock(
    code: str,
    calib: FovCalibration,
    level: int,
    frames: int,
    seed: int = 42,
    terrain: str = "forest",
) -> LevelMetrics:
    H = calib.H_screen_to_cam()
    if H is None:
        raise ValueError("Calibration missing homography_screen_to_cam.")

    patched = patch_constants(code, ROTATE_90_CW=calib.rotate_cw)
    gen = SAREnvironmentGenerator(calib, level=level, seed=seed, terrain=terrain)
    rng = np.random.default_rng(seed + level * 31)

    def next_cam_frame() -> Tuple[np.ndarray, FrameGroundTruth]:
        screen, gt = gen.next_frame()
        cam_bgr = _warp_screen_to_mock_cam(screen, H, calib.camera_w, calib.camera_h, rng)
        return cam_bgr, gt

    res = run_mock_script(
        patched,
        next_cam_frame=next_cam_frame,
        max_snapshots=frames,
        rotate_cw_expected=calib.rotate_cw,
    )

    pairs: List[Tuple[FrameGroundTruth, TelemetryRecord]] = []
    for gt, ln in res.telemetry_pairs:
        rec = parse_telemetry_line(ln)
        if rec is not None:
            pairs.append((gt, rec))

    if not res.crashed and len(pairs) < max(1, frames // 2):
        return score_level(
            level,
            pairs,
            calib,
            memory_errors=res.memory_errors,
            crashed=True,
            error=f"Insufficient TELEMETRY lines emitted ({len(pairs)}/{frames}).",
        )
    return score_level(
        level,
        pairs,
        calib,
        memory_errors=res.memory_errors,
        crashed=res.crashed,
        error=res.error,
    )


# -------------------------------------------------------------------- hardware
def _calibrated_cam_roi(calib: FovCalibration) -> Optional[Tuple[int, int, int, int]]:
    """Project the calibrated screen ROI into camera (240x320) coords so bench
    evaluations ignore room lights/reflections outside the monitor."""
    H = calib.H_screen_to_cam()
    if H is None:
        return None
    pts = np.float64([
        [calib.roi_x, calib.roi_y],
        [calib.roi_x + calib.roi_w, calib.roi_y],
        [calib.roi_x + calib.roi_w, calib.roi_y + calib.roi_h],
        [calib.roi_x, calib.roi_y + calib.roi_h],
    ]).reshape(-1, 1, 2)
    cam_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    x0 = max(0, int(math.floor(cam_pts[:, 0].min())))
    y0 = max(0, int(math.floor(cam_pts[:, 1].min())))
    x1 = min(calib.camera_w, int(math.ceil(cam_pts[:, 0].max())))
    y1 = min(calib.camera_h, int(math.ceil(cam_pts[:, 1].max())))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _patch_candidate(code: str, calib: FovCalibration) -> str:
    kw = {"ROTATE_90_CW": calib.rotate_cw}
    if "SEARCH_ROI" in code:
        roi = _calibrated_cam_roi(calib)
        if roi is not None:
            kw["SEARCH_ROI"] = roi
    return patch_constants(code, **kw)


def evaluate_level_usb(
    code: str,
    calib: FovCalibration,
    level: int,
    frames: int,
    port: Optional[str] = None,
    seed: int = 42,
    terrain: str = "forest",
    sim_fps: float = 30.0,
    pipeline_latency_s: float = 0.075,
) -> LevelMetrics:
    H = calib.H_screen_to_cam()
    if H is None:
        raise ValueError("Calibration missing homography_screen_to_cam.")

    patched = _patch_candidate(code, calib)
    gen = SAREnvironmentGenerator(calib, level=level, seed=seed, terrain=terrain)

    win = "SAR-EDGE-FORGE HIL Evaluation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    gt_history: Deque[Tuple[float, FrameGroundTruth]] = deque(maxlen=600)
    gt_lock = threading.Lock()
    records: List[Tuple[float, TelemetryRecord]] = []
    rec_lock = threading.Lock()
    stop_evt = threading.Event()
    err_info = {"crashed": False, "mem": 0, "msg": ""}

    # Render initial frame before starting camera so auto-exposure locks on the SAR scene
    init_frame, init_gt = gen.next_frame()
    cv2.imshow(win, init_frame)
    cv2.waitKey(250)

    def reader_worker() -> None:
        try:
            with OpenMVLink(port) as cam:
                cam.start_script(patched)
                for ln in cam.lines(timeout=max(20.0, frames / 8.0 + 12.0)):
                    if stop_evt.is_set():
                        break
                    if not ln:
                        continue
                    now = time.monotonic()
                    rec = parse_telemetry_line(ln, t_recv=now)
                    if rec is not None:
                        with rec_lock:
                            records.append((now, rec))
                            if len(records) >= frames:
                                break
        except OpenMVError as e:
            msg = str(e)
            err_info["crashed"] = True
            err_info["msg"] = msg.strip().splitlines()[-1][:240] if msg.strip() else "OpenMVError"
            if "MemoryError" in msg:
                err_info["mem"] += 1
        except Exception as e:
            err_info["crashed"] = True
            err_info["msg"] = f"{type(e).__name__}: {e}"[:240]
        finally:
            stop_evt.set()

    th = threading.Thread(target=reader_worker, daemon=True)
    th.start()

    period = 1.0 / max(1.0, sim_fps)
    warmup_done = False
    t_start = time.monotonic()
    max_wall = max(25.0, frames / 6.0 + 15.0)
    try:
        while not stop_evt.is_set():
            t0 = time.monotonic()
            if t0 - t_start > max_wall:
                err_info["crashed"] = True
                err_info["msg"] = f"Timeout waiting for {frames} TELEMETRY frames (got {len(records)})."
                break

            with rec_lock:
                got_telemetry = len(records) > 0

            # Keep showing initial scene during camera's 1.5s skip_frames exposure lock
            if not warmup_done:
                if got_telemetry:
                    warmup_done = True
                else:
                    cv2.imshow(win, init_frame)
                    with gt_lock:
                        gt_history.append((time.monotonic(), init_gt))
                    k = cv2.waitKey(20) & 0xFF
                    if k in (ord("q"), ord("Q"), 27):
                        err_info["crashed"] = True
                        err_info["msg"] = "Aborted by user."
                        break
                    continue

            frame, gt = gen.next_frame()
            t_disp = time.monotonic()
            cv2.imshow(win, frame)
            with gt_lock:
                gt_history.append((t_disp, gt))

            wait_ms = max(1, int((period - (time.monotonic() - t0)) * 1000))
            k = cv2.waitKey(wait_ms) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                err_info["crashed"] = True
                err_info["msg"] = "Aborted by user."
                break
    finally:
        stop_evt.set()
        th.join(timeout=4.0)
        cv2.destroyAllWindows()

    # Match each telemetry record to the Ground Truth displayed `pipeline_latency_s` earlier
    with gt_lock:
        hist = list(gt_history)
    pairs: List[Tuple[FrameGroundTruth, TelemetryRecord]] = []
    if hist:
        times = np.array([t for t, _ in hist], dtype=np.float64)
        for t_recv, rec in records[:frames]:
            target_t = t_recv - pipeline_latency_s
            idx = int(np.argmin(np.abs(times - target_t)))
            pairs.append((hist[idx][1], rec))

    if not err_info["crashed"] and len(pairs) < max(1, frames // 2):
        err_info["crashed"] = True
        err_info["msg"] = f"Insufficient TELEMETRY frames ({len(pairs)}/{frames})."

    return score_level(
        level,
        pairs,
        calib,
        memory_errors=err_info["mem"],
        crashed=err_info["crashed"],
        error=err_info["msg"],
    )


# ------------------------------------------------------------------ public API
def evaluate_candidate(
    script_path: Path,
    calib_path: Path = DEFAULT_FOV_PATH,
    levels: Optional[List[int]] = None,
    frames_per_level: int = 60,
    mock: bool = False,
    port: Optional[str] = None,
    seed: int = 42,
    terrain: str = "forest",
    log_dir: Optional[Path] = DEFAULT_LOG_DIR,
) -> EvaluationReport:
    calib = FovCalibration.load(calib_path)
    code = Path(script_path).read_text()
    target_levels = levels or [1, 2, 3, 4, 5]

    if not mock:
        port = port or find_openmv_port()
        if not port:
            raise OpenMVError("No OpenMV camera detected on USB. Connect camera or use --mock.")

    level_metrics: List[LevelMetrics] = []
    for lvl in target_levels:
        if mock:
            m = evaluate_level_mock(code, calib, lvl, frames_per_level, seed=seed, terrain=terrain)
        else:
            m = evaluate_level_usb(code, calib, lvl, frames_per_level, port=port, seed=seed, terrain=terrain)
        level_metrics.append(m)

    report = aggregate_report(str(script_path), mock=mock, levels=level_metrics)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(script_path).stem
        out_file = log_dir / f"eval_{stem}_{'mock' if mock else 'usb'}_{ts}.json"
        out_file.write_text(json.dumps(report.model_dump(), indent=2, ensure_ascii=False) + "\n")

    return report


def print_report(report: EvaluationReport) -> None:
    mode = "MOCK" if report.mock else "USB-HIL"
    print(f"\n=== EVALUATION REPORT [{mode}] : {report.candidate_path} ===")
    print(f"{'Lvl':<4} {'Name':<27} {'Rec%':>6} {'IoU':>6} {'Err(px)':>8} {'FPR%':>6} {'FPS':>6} {'Errs':>5}")
    print("-" * 74)
    for m in report.levels:
        status = "CRASH" if m.crashed else f"{m.memory_errors}"
        print(
            f"L{m.level:<3} {m.level_name:<27} "
            f"{m.recall*100:6.1f} {m.mean_iou:6.3f} {m.mean_centroid_err_px:8.2f} "
            f"{m.fpr*100:6.1f} {m.mean_fps:6.1f} {status:>5}"
        )
    print("-" * 74)
    print(
        f"OVERALL: Recall={report.overall_recall*100:.1f}% | IoU={report.overall_iou:.3f} | "
        f"Err={report.overall_centroid_err_px:.2f}px | FPR={report.overall_fpr*100:.1f}% | "
        f"FPS={report.overall_fps:.1f} | MemErr={report.total_memory_errors}"
    )
    print(
        f"FITNESS={report.fitness_score:.2f} | "
        f"MEETS_MIN={report.meets_minimum_targets} | MEETS_OPT={report.meets_optimal_targets}"
    )
    if report.failure_diagnosis:
        print("DIAGNOSIS:")
        for d in report.failure_diagnosis:
            print(f"  - {d}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", required=True, help="path to MicroPython candidate script")
    ap.add_argument("--calib", default=str(DEFAULT_FOV_PATH))
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--frames", type=int, default=60, help="frames per level")
    ap.add_argument("--mock", action="store_true", help="run offline using virtual OpenMV shim")
    ap.add_argument("--port", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--terrain", choices=["forest", "maritime"], default="forest")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    report = evaluate_candidate(
        script_path=Path(args.script),
        calib_path=Path(args.calib),
        levels=args.levels,
        frames_per_level=args.frames,
        mock=args.mock,
        port=args.port,
        seed=args.seed,
        terrain=args.terrain,
        log_dir=None if args.no_log else DEFAULT_LOG_DIR,
    )
    print_report(report)
    return 0 if report.meets_minimum_targets else 1


if __name__ == "__main__":
    sys.exit(main())
