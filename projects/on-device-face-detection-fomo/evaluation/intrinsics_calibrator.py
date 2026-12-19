#!/usr/bin/env python3
"""Zero-print fixed camera intrinsics calibrator (laptop screen chessboard).

Displays a physically scaled chessboard fullscreen on the laptop monitor
(default 345 x 195 mm, 1366 x 768 px) so NO printing is required. The user
points and tilts the OpenMV Cam H7 Plus at the screen from multiple angles
until N valid views are captured, then solves ``K`` and ``dist_coeffs`` via
``cv2.calibrateCamera`` and saves ``config/camera_intrinsics.json``.

Usage
-----
  venv/bin/python evaluation/intrinsics_calibrator.py --rotate ccw --views 12
  venv/bin/python evaluation/intrinsics_calibrator.py --mock --headless --auto
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess

os.environ.setdefault("DISPLAY", ":0.0")
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.fov_config import (  # noqa: E402
    DEFAULT_FOV_PATH,
    DEFAULT_INTRINSICS_PATH,
    CameraIntrinsics,
    FovCalibration,
    SensorOrientation,
)
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402
from evaluation.physical_guided_gui import play_attention_cue  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIB_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "fov_calib_script.py"
WIN_BOARD = "SAR-EDGE-FORGE Screen Chessboard"


def detect_screen_size() -> Tuple[int, int]:
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            if "*" in line:
                w, h = line.split()[0].split("x")
                return int(w), int(h.split("_")[0])
    except Exception:
        pass
    return 1366, 768


def build_screen_chessboard_canvas(
    screen_w: int,
    screen_h: int,
    cols: int,
    rows: int,
    sidebar_w: int = 230,
) -> Tuple[np.ndarray, int]:
    """Build a fullscreen white-backed chessboard with a narrow left HUD strip.

    Returns ``(canvas_bgr, square_px)``.
    """
    canvas = np.full((screen_h, screen_w, 3), 245, dtype=np.uint8)
    canvas[:, :sidebar_w] = 28

    avail_w = screen_w - sidebar_w - 60
    avail_h = screen_h - 60
    sq_px = max(24, min(avail_w // (cols + 1), avail_h // (rows + 1)))

    board_w = (cols + 1) * sq_px
    board_h = (rows + 1) * sq_px
    ox = sidebar_w + (screen_w - sidebar_w - board_w) // 2
    oy = (screen_h - board_h) // 2

    # Bright white quiet zone around the board
    cv2.rectangle(canvas, (ox - 24, oy - 24), (ox + board_w + 24, oy + board_h + 24), (255, 255, 255), -1)

    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0 = ox + c * sq_px
                y0 = oy + r * sq_px
                canvas[y0:y0 + sq_px, x0:x0 + sq_px] = (0, 0, 0)

    return canvas, sq_px


def _orientation_for_mode(mode: str) -> Tuple[int, int, SensorOrientation]:
    if mode == "cw":
        return 240, 320, SensorOrientation(transpose=True, hmirror=True, vflip=False)
    if mode == "ccw":
        return 240, 320, SensorOrientation(transpose=True, hmirror=False, vflip=True)
    return 320, 240, SensorOrientation(transpose=False, hmirror=False, vflip=False)


def _default_rotate_mode() -> str:
    if DEFAULT_FOV_PATH.exists():
        try:
            fov = FovCalibration.load(DEFAULT_FOV_PATH)
            return "cw" if fov.rotate_cw else "ccw"
        except Exception:
            pass
    return "ccw"


class _StreamWorker(threading.Thread):
    def __init__(self, port: Optional[str], rotate_mode: str):
        super().__init__(daemon=True)
        self.port = port
        self.rotate_mode = rotate_mode
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.status = "connecting"
        self.error = ""
        self.fw = "?"

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        code = patch_constants(
            CALIB_SCRIPT.read_text(),
            ROTATE_MODE=self.rotate_mode,
            USE_RGB565=False,
            FIND_TAGS=False,
            PREVIEW_EVERY=1,
            PREVIEW_QUALITY=65,
        )
        while not self._stop.is_set():
            try:
                with self.lock:
                    self.status = "connecting"
                    self.error = ""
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
                        if ln.startswith("INFO:"):
                            try:
                                info = json.loads(ln[5:])
                                with self.lock:
                                    self.fw = str(info.get("fw", "?"))
                            except ValueError:
                                pass
                        elif ln.startswith("FRAME:"):
                            try:
                                buf = np.frombuffer(base64.b64decode(ln[6:]), np.uint8)
                                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                                if img is not None:
                                    with self.lock:
                                        self.latest_frame = img
                                        self.status = "streaming"
                            except Exception:
                                pass
                    cam.stop()
                    break
            except OpenMVError as e:
                with self.lock:
                    self.status = "error"
                    self.error = str(e).strip().splitlines()[-1][:140]
                time.sleep(1.2)
            except Exception as e:
                with self.lock:
                    self.status = "error"
                    self.error = f"{type(e).__name__}: {e}"[:140]
                time.sleep(1.2)


def _mock_screen_chessboard_views(
    cam_w: int,
    cam_h: int,
    cols: int,
    rows: int,
    sq_w_cm: float,
    sq_h_cm: float,
    n_views: int,
) -> List[np.ndarray]:
    """Synthesize distorted camera views of the laptop-screen chessboard."""
    K_true = np.array([
        [295.0, 0.0, cam_w * 0.5],
        [0.0, 295.0, cam_h * 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D_true = np.array([-0.18, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    sq_px = 60
    margin = 60
    bw = (cols + 1) * sq_px + 2 * margin
    bh = (rows + 1) * sq_px + 2 * margin
    board = np.full((bh, bw), 245, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = margin + r * sq_px, margin + c * sq_px
                board[y0:y0 + sq_px, x0:x0 + sq_px] = 0

    board_w_cm = bw * (sq_w_cm / sq_px)
    board_h_cm = bh * (sq_h_cm / sq_px)

    rng = np.random.default_rng(101)
    u_grid, v_grid = np.meshgrid(np.arange(cam_w, dtype=np.float32), np.arange(cam_h, dtype=np.float32))
    views: List[np.ndarray] = []

    for _ in range(n_views):
        rvec = np.array([[rng.uniform(-0.42, 0.42)], [rng.uniform(-0.42, 0.42)], [rng.uniform(-0.55, 0.55)]], np.float64)
        tvec = np.array([[rng.uniform(-2.5, 2.5)], [rng.uniform(-2.5, 2.5)], [rng.uniform(26.0, 42.0)]], np.float64)
        R, _ = cv2.Rodrigues(rvec)
        P_plane = K_true @ np.column_stack([R[:, 0], R[:, 1], tvec[:, 0]])
        S_b2cm = np.array([
            [board_w_cm / bw, 0.0, -board_w_cm * 0.5],
            [0.0, board_h_cm / bh, -board_h_cm * 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_ideal_to_board = np.linalg.inv(P_plane @ S_b2cm)

        pts_cam = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 1, 2)
        undist_norm = cv2.undistortPoints(pts_cam, K_true, D_true).reshape(-1, 2)
        pts_ideal = undist_norm * np.array([K_true[0, 0], K_true[1, 1]]) + np.array([K_true[0, 2], K_true[1, 2]])
        board_xy = cv2.perspectiveTransform(pts_ideal.reshape(-1, 1, 2), H_ideal_to_board).reshape(cam_h, cam_w, 2).astype(np.float32)

        warped = cv2.remap(board, board_xy[..., 0], board_xy[..., 1], cv2.INTER_LINEAR, borderValue=140)
        warped = cv2.GaussianBlur(warped, (3, 3), 0.45)
        views.append(np.clip(warped.astype(np.float32) + rng.normal(0.0, 2.0, warped.shape), 0, 255).astype(np.uint8))
    return views


def calibrate_from_views(
    views: List[np.ndarray],
    cols: int,
    rows: int,
    sq_w_cm: float,
    sq_h_cm: float,
    cam_w: int,
    cam_h: int,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, 0] = grid[:, 0] * float(sq_w_cm)
    objp[:, 1] = grid[:, 1] * float(sq_h_cm)

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for gray in views:
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            refined = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)

    if len(obj_points) < 3:
        raise RuntimeError(f"Only {len(obj_points)} valid chessboard views detected (need >= 3).")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, (cam_w, cam_h), None, None)
    return K, dist.flatten(), float(rms), len(obj_points)


def run_intrinsics_calibration(args: argparse.Namespace) -> int:
    sw, sh = tuple(int(v) for v in args.screen.lower().split("x")) if args.screen else detect_screen_size()
    sidebar_w = 240
    base_canvas, sq_px = build_screen_chessboard_canvas(sw, sh, args.cols, args.rows, sidebar_w=sidebar_w)

    # Exact physical square size on the laptop display (345 x 195 mm default)
    sq_w_cm = sq_px * (args.screen_w_mm / float(sw)) / 10.0
    sq_h_cm = sq_px * (args.screen_h_mm / float(sh)) / 10.0
    sq_avg_cm = 0.5 * (sq_w_cm + sq_h_cm)

    rotate_mode = args.rotate or _default_rotate_mode()
    cam_w, cam_h, sensor_cfg = _orientation_for_mode(rotate_mode)
    out_path = Path(args.output)

    print(f"[intrinsics] Screen {sw}x{sh} px ({args.screen_w_mm:.1f}x{args.screen_h_mm:.1f} mm) -> "
          f"{args.cols}x{args.rows} board, square={sq_px}px ({sq_w_cm*10:.2f}x{sq_h_cm*10:.2f} mm).")

    if args.mock:
        views = _mock_screen_chessboard_views(cam_w, cam_h, args.cols, args.rows, sq_w_cm, sq_h_cm, args.views)
        if not args.headless:
            cv2.namedWindow(WIN_BOARD, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.setWindowProperty(WIN_BOARD, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            for idx, v in enumerate(views):
                disp = base_canvas.copy()
                pv = cv2.resize(cv2.cvtColor(v, cv2.COLOR_GRAY2BGR), (210, int(210 * cam_h / cam_w)))
                disp[16:16 + pv.shape[0], 15:15 + pv.shape[1]] = pv
                cv2.putText(disp, f"MOCK VIEW {idx+1}/{len(views)}", (15, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
                cv2.imshow(WIN_BOARD, disp)
                cv2.waitKey(100)
            cv2.destroyAllWindows()

        K, dist, rms, n_ok = calibrate_from_views(views, args.cols, args.rows, sq_w_cm, sq_h_cm, cam_w, cam_h)
        cfg = CameraIntrinsics(
            mock=True,
            firmware="mock",
            camera_w=cam_w,
            camera_h=cam_h,
            rotate_mode=rotate_mode,
            sensor=sensor_cfg,
            pattern_cols=args.cols,
            pattern_rows=args.rows,
            square_size_cm=round(sq_avg_cm, 4),
            screen_w_mm=args.screen_w_mm,
            screen_h_mm=args.screen_h_mm,
            num_views=n_ok,
            camera_matrix=K.tolist(),
            dist_coeffs=[float(x) for x in dist],
            reprojection_rms_px=round(rms, 4),
            notes="Mock laptop-screen chessboard intrinsics verification.",
        )
        cfg.save(out_path)
        print(f"[intrinsics] Saved {out_path} (mock, {n_ok}/{args.views} views, RMS={rms:.4f} px, fx={K[0,0]:.1f}, fy={K[1,1]:.1f}).")
        return 0

    port = args.port or find_openmv_port()
    if not port:
        raise SystemExit("ERROR: No OpenMV detected on USB. Connect camera or use --mock.")

    cv2.namedWindow(WIN_BOARD, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.setWindowProperty(WIN_BOARD, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WIN_BOARD, base_canvas)
    cv2.waitKey(250)  # show board BEFORE camera locks exposure

    worker = _StreamWorker(port, rotate_mode)
    worker.start()

    captured_views: List[np.ndarray] = []
    last_mean_corner: Optional[np.ndarray] = None
    last_cap_t = 0.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    auto_cap = bool(args.auto)

    print(f"[intrinsics] Point & tilt OpenMV on {port} at the laptop screen chessboard from different angles.")
    print("[intrinsics] Keys: SPACE=capture | A=auto-capture | S=solve & save | Q=quit")

    try:
        while True:
            with worker.lock:
                frame = None if worker.latest_frame is None else worker.latest_frame.copy()
                status, err, fw = worker.status, worker.error, worker.fw

            disp = base_canvas.copy()
            found = False
            if frame is not None:
                found, corners = cv2.findChessboardCorners(
                    frame, (args.cols, args.rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
                )
                vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                if found:
                    refined = cv2.cornerSubPix(frame, corners, (5, 5), (-1, -1), criteria)
                    cv2.drawChessboardCorners(vis, (args.cols, args.rows), refined, found)
                    now = time.monotonic()
                    if auto_cap and (now - last_cap_t > 0.7):
                        mean_c = refined.reshape(-1, 2).mean(axis=0)
                        if last_mean_corner is None or np.linalg.norm(mean_c - last_mean_corner) >= 18.0:
                            captured_views.append(frame.copy())
                            last_mean_corner = mean_c
                            last_cap_t = now
                            play_attention_cue(1040, 90)
                            print(f"[intrinsics] Captured view {len(captured_views)}/{args.views}")

                pv = cv2.resize(vis, (210, int(210 * cam_h / cam_w)), interpolation=cv2.INTER_NEAREST)
                disp[16:16 + pv.shape[0], 15:15 + pv.shape[1]] = pv

            # Left sidebar status (never touches the white chessboard zone)
            y_txt = 315
            rows_txt = [
                ("INTRINSICS", (0, 220, 255)),
                (f"Screen: {args.screen_w_mm:.0f}x{args.screen_h_mm:.0f}mm", (200, 200, 200)),
                (f"Square: {sq_w_cm*10:.1f}mm", (200, 200, 200)),
                (f"Cam: {status}", (0, 220, 0) if status == "streaming" else (0, 190, 255)),
                (f"Board: {'OK' if found else 'SEARCH'}", (0, 230, 0) if found else (80, 130, 255)),
                (f"Views: {len(captured_views)}/{args.views}", (255, 255, 255)),
                (f"Auto: {'ON' if auto_cap else 'OFF'}", (0, 220, 255)),
                ("", (0, 0, 0)),
                ("SPACE: capture", (175, 175, 175)),
                ("A: toggle auto", (175, 175, 175)),
                ("S: solve & save", (175, 175, 175)),
                ("Q: quit", (175, 175, 175)),
            ]
            if err:
                rows_txt.append((f"ERR: {err[:24]}", (0, 60, 255)))
            for i, (txt, col) in enumerate(rows_txt):
                if txt:
                    cv2.putText(disp, txt, (14, y_txt + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            cv2.imshow(WIN_BOARD, disp)

            if args.auto and len(captured_views) >= args.views:
                break

            k = cv2.waitKey(25) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                return 1
            if k == ord(" ") and found:
                captured_views.append(frame.copy())
                last_mean_corner = corners.reshape(-1, 2).mean(axis=0)
                play_attention_cue(1040, 90)
                print(f"[intrinsics] Captured view {len(captured_views)}/{args.views}")
            elif k in (ord("a"), ord("A")):
                auto_cap = not auto_cap
            elif k in (ord("s"), ord("S")) and len(captured_views) >= 4:
                break
    finally:
        worker.stop()
        worker.join(timeout=3.0)
        cv2.destroyAllWindows()

    K, dist, rms, n_ok = calibrate_from_views(captured_views, args.cols, args.rows, sq_w_cm, sq_h_cm, cam_w, cam_h)
    cfg = CameraIntrinsics(
        mock=False,
        firmware=fw,
        camera_w=cam_w,
        camera_h=cam_h,
        rotate_mode=rotate_mode,
        sensor=sensor_cfg,
        pattern_cols=args.cols,
        pattern_rows=args.rows,
        square_size_cm=round(sq_avg_cm, 4),
        screen_w_mm=args.screen_w_mm,
        screen_h_mm=args.screen_h_mm,
        num_views=n_ok,
        camera_matrix=K.tolist(),
        dist_coeffs=[float(x) for x in dist],
        reprojection_rms_px=round(rms, 4),
    )
    cfg.save(out_path)
    print(f"[intrinsics] Saved {out_path} ({n_ok} views, RMS={rms:.4f} px, fx={K[0,0]:.1f}, fy={K[1,1]:.1f}).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", default=None, help="screen resolution WxH (default: xrandr)")
    ap.add_argument("--screen-w-mm", type=float, default=345.0, help="physical laptop screen width (mm)")
    ap.add_argument("--screen-h-mm", type=float, default=195.0, help="physical laptop screen height (mm)")
    ap.add_argument("--cols", type=int, default=9, help="inner chessboard corners horizontally")
    ap.add_argument("--rows", type=int, default=6, help="inner chessboard corners vertically")
    ap.add_argument("--views", type=int, default=12, help="target number of views to capture")
    ap.add_argument("--rotate", choices=["cw", "ccw", "none"], default=None, help="camera mounting orientation")
    ap.add_argument("--port", default=None)
    ap.add_argument("--mock", action="store_true", help="run offline using virtual distorted chessboard")
    ap.add_argument("--headless", action="store_true", help="no GUI window (only with --mock)")
    ap.add_argument("--auto", action="store_true", help="auto-capture views and save")
    ap.add_argument("--output", default=str(DEFAULT_INTRINSICS_PATH))
    args = ap.parse_args()
    if args.headless and not args.mock:
        ap.error("--headless requires --mock")
    return run_intrinsics_calibration(args)


if __name__ == "__main__":
    sys.exit(main())
