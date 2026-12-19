#!/usr/bin/env python3
"""Zero-print dynamic floor extrinsics calibrator using a mobile phone on the floor.

Replaces printed floor tags: displays a single AprilTag (TAG36H11, ID 0) on a
smartphone placed flat on the floor with:
  - White outer background square side = 72 mm (7.2 cm)
  - Black AprilTag square side         = 64 mm (6.4 cm)

The GUI streams the live OpenMV camera feed and guides the user sequentially
to move the phone to multiple points across the floor (e.g. 5 points). Using
camera intrinsics ``K, D`` (from ``config/camera_intrinsics.json``) and the
known 6.4 cm tag side at each placement, it solves the global floor plane
normal, camera height/tilt, metric homography ``H_pix_to_cm``, and floor
polygon, saves ``config/floor_extrinsics.json``, and automatically rebuilds
``openmv_firmware/deployed_main.py`` via ``agent/firmware_builder.py``.

Usage
-----
  venv/bin/python evaluation/extrinsics_calibrator.py --generate-mobile-tag config/mobile_tag
  venv/bin/python evaluation/extrinsics_calibrator.py --points 5
  venv/bin/python evaluation/extrinsics_calibrator.py --mock --headless --auto
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys

os.environ.setdefault("DISPLAY", ":0.0")
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.firmware_builder import build_deployed_firmware  # noqa: E402
from evaluation.fov_config import (  # noqa: E402
    DEFAULT_EXTRINSICS_PATH,
    DEFAULT_FOV_PATH,
    DEFAULT_INTRINSICS_PATH,
    CameraIntrinsics,
    FloorExtrinsics,
    FovCalibration,
)
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402
from evaluation.physical_guided_gui import play_attention_cue  # noqa: E402
from sar_simulator.fiducials import detect_tags_cv, tag_image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIB_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "fov_calib_script.py"
WIN = "SAR-EDGE-FORGE Mobile Floor Extrinsics"

DEFAULT_TAG_ID = 0
DEFAULT_WHITE_MM = 72.0
DEFAULT_BLACK_MM = 64.0


def generate_mobile_tag_assets(
    out_dir: Path,
    tag_id: int = DEFAULT_TAG_ID,
    white_mm: float = DEFAULT_WHITE_MM,
    black_mm: float = DEFAULT_BLACK_MM,
) -> Tuple[Path, Path]:
    """Generate PNG (exact 72:64 ratio) and standalone CSS-mm HTML for the phone."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 800 px black tag + 50 px white margin per side = 900 px total (ratio 72:64 = 9:8)
    black_px = 800
    white_px = int(round(black_px * (white_mm / black_mm)))
    margin = (white_px - black_px) // 2
    img = np.full((white_px, white_px), 255, dtype=np.uint8)
    img[margin:margin + black_px, margin:margin + black_px] = tag_image(tag_id, black_px)

    png_path = out_dir / f"mobile_tag_36h11_id{tag_id}.png"
    cv2.imwrite(str(png_path), img)

    # Also write an HTML page with CSS physical mm sizing so opening it in a phone browser
    # renders the exact 72mm white square & 64mm black tag!
    _, enc = cv2.imencode(".png", tag_image(tag_id, 400))
    b64 = base64.b64encode(enc.tobytes()).decode()
    html_path = out_dir / "mobile_tag.html"
    html_path.write_text(f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
<title>SAR Floor AprilTag ID {tag_id}</title>
<style>
  body {{ margin:0; background:#111; color:#ccc; font-family:sans-serif; display:flex;
         flex-direction:column; align-items:center; justify-content:center; min-height:100vh; }}
  .white-box {{ width:{white_mm:.1f}mm; height:{white_mm:.1f}mm; background:#fff;
               display:flex; align-items:center; justify-content:center; }}
  .white-box img {{ width:{black_mm:.1f}mm; height:{black_mm:.1f}mm; image-rendering:pixelated; }}
  p {{ margin-top:12px; font-size:13px; text-align:center; }}
</style>
</head>
<body>
  <div class="white-box"><img src="data:image/png;base64,{b64}" alt="TAG36H11 ID {tag_id}"></div>
  <p>TAG36H11 ID {tag_id} | Blanco: {white_mm:.0f} mm | Negro: {black_mm:.0f} mm<br>Sube el brillo de la pantalla y pon el movil plano en el suelo</p>
</body>
</html>
""")
    return png_path, html_path


def _resolve_rotate_mode(arg_rot: Optional[str], intrinsics: Optional[CameraIntrinsics]) -> Tuple[str, int, int]:
    if arg_rot is not None:
        mode = arg_rot
    elif intrinsics is not None:
        mode = intrinsics.rotate_mode
    elif DEFAULT_FOV_PATH.exists():
        try:
            fov = FovCalibration.load(DEFAULT_FOV_PATH)
            mode = "cw" if fov.rotate_cw else "ccw"
        except Exception:
            mode = "ccw"
    else:
        mode = "ccw"
    if mode in ("cw", "ccw"):
        return mode, 240, 320
    return "none", 320, 240


def _guided_waypoints(cam_w: int, cam_h: int, n_points: int) -> List[Tuple[int, int]]:
    """Target positions across the readable floor FOV (normalized -> camera px)."""
    norm_pts = [
        (0.50, 0.80),  # 1: center-near
        (0.24, 0.78),  # 2: near-left
        (0.76, 0.78),  # 3: near-right
        (0.72, 0.58),  # 4: mid-far-right (reachable with 64mm phone tag)
        (0.28, 0.58),  # 5: mid-far-left
        (0.50, 0.66),  # 6: center
    ]
    pts = [(int(round(fx * cam_w)), int(round(fy * cam_h))) for fx, fy in norm_pts[:n_points]]
    return pts


class _TagStreamWorker(threading.Thread):
    def __init__(self, port: Optional[str], rotate_mode: str, tag_id: int = DEFAULT_TAG_ID):
        super().__init__(daemon=True)
        self.port = port
        self.rotate_mode = rotate_mode
        self.tag_id = tag_id
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.history: Deque[Tuple[float, Tuple[float, float], np.ndarray]] = deque(maxlen=25)
        self.preview: Optional[np.ndarray] = None
        self.status = "connecting"
        self.error = ""
        self.fw = "?"
        self.fps = 0.0

    def stop(self) -> None:
        self._stop.set()

    def clear_history(self) -> None:
        with self.lock:
            self.history.clear()

    def run(self) -> None:
        code = patch_constants(
            CALIB_SCRIPT.read_text(),
            ROTATE_MODE=self.rotate_mode,
            USE_RGB565=False,
            FIND_TAGS=True,
            PREVIEW_EVERY=2,
            PREVIEW_QUALITY=45,
            VALID_IDS=(self.tag_id,),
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
                        elif ln.startswith("CALIB:"):
                            try:
                                d = json.loads(ln[6:])
                                k = str(self.tag_id)
                                with self.lock:
                                    self.fps = float(d.get("fps", 0.0))
                                    self.status = "streaming"
                                    if k in d.get("tags", {}) and k in d.get("corners", {}):
                                        ctr = (float(d["tags"][k][0]), float(d["tags"][k][1]))
                                        crn = np.array(d["corners"][k], dtype=np.float64).reshape(4, 2)
                                        self.history.append((time.monotonic(), ctr, crn))
                            except ValueError:
                                pass
                        elif ln.startswith("FRAME:"):
                            try:
                                buf = np.frombuffer(base64.b64decode(ln[6:]), np.uint8)
                                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                                if img is not None:
                                    with self.lock:
                                        self.preview = img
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


# =============================================================================
#  Multi-placement Floor Plane Solver (from M placements of a single 64 mm tag)
# =============================================================================
def _ray_plane_intersect(rays: np.ndarray, normal: np.ndarray) -> Optional[np.ndarray]:
    """Intersect Nx3 rays with plane ``normal . X + 1 = 0`` (camera at origin)."""
    denom = rays @ normal
    if np.any(denom <= 1e-4):
        return None
    return -rays / denom[:, None]


def solve_floor_from_mobile_placements(
    placements_corners_px: List[np.ndarray],
    black_mm: float,
    cam_w: int,
    cam_h: int,
    rotate_mode: str,
    intrinsics: Optional[CameraIntrinsics],
    mock: bool,
    fw: str,
) -> FloorExtrinsics:
    """Recover global floor plane normal, camera height/tilt and ``H_pix_to_cm``.

    Each placement provides the 4 pixel corners of the same physical ``black_mm``
    square lying flat on the floor. Across >= 3 placements, perspective foreshortening
    and uniform physical tag scale uniquely determine the floor normal & height.
    """
    if len(placements_corners_px) < 3:
        raise RuntimeError(f"Need >= 3 floor phone placements, got {len(placements_corners_px)}.")

    tag_cm = black_mm / 10.0
    if intrinsics is not None:
        K = intrinsics.K()
        D = intrinsics.D()
    else:
        K = np.array([[295.0, 0.0, cam_w * 0.5], [0.0, 295.0, cam_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.zeros(5, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    # Undistort all corner points & compute unit-camera-frame rays (in Z-forward frame)
    undist_list: List[np.ndarray] = []
    rays_list: List[np.ndarray] = []
    for crn in placements_corners_px:
        u = cv2.undistortPoints(crn.reshape(-1, 1, 2), K, D, P=K).reshape(4, 2)
        undist_list.append(u)
        hom = np.column_stack([u, np.ones(4, dtype=np.float64)])
        rays_list.append((K_inv @ hom.T).T)

    # Parameterize floor normal pointing toward camera: n = [nx, ny, nz] with nz < 0
    # Wait: camera looks along +Z, floor is in front (Z > 0), so plane n . X + 1 = 0
    # requires n . rays < 0? Let's write plane as n . X = 1 (so n . rays > 0)!
    def eval_normal(ax: float, ay: float) -> float:
        # ax, ay in radians -> normal pointing from origin toward floor: [sin(ax), sin(ay), cos]
        s2 = ax * ax + ay * ay
        if s2 >= 1.4:
            return 1e9
        n = np.array([math.sin(ax), math.sin(ay), math.cos(math.sqrt(s2))], dtype=np.float64)
        n /= np.linalg.norm(n)

        sides = []
        sq_err = 0.0
        for rays in rays_list:
            denom = rays @ n
            if np.any(denom <= 0.08):
                return 1e9
            pts = rays / denom[:, None]
            # 4 edges + 2 diagonals of the unit-plane quad
            e = [np.linalg.norm(pts[(j + 1) % 4] - pts[j]) for j in range(4)]
            d1 = np.linalg.norm(pts[2] - pts[0])
            d2 = np.linalg.norm(pts[3] - pts[1])
            m_e = sum(e) * 0.25
            if m_e <= 1e-6:
                return 1e9
            sides.extend(e)
            # Squareness residual: equal 4 edges + equal diagonals (= sqrt(2)*edge)
            sq_err += sum(((ej - m_e) / m_e) ** 2 for ej in e)
            sq_err += ((d1 - d2) / m_e) ** 2
            sq_err += ((0.5 * (d1 + d2) - math.sqrt(2.0) * m_e) / m_e) ** 2

        sides_a = np.array(sides, dtype=np.float64)
        # Global scale consistency: all tags on the floor have the exact same 6.4 cm physical side!
        scale_err = float(np.var(sides_a) / max(1e-9, float(np.mean(sides_a)) ** 2))
        return sq_err / len(rays_list) + 4.0 * scale_err

    # Coarse grid + multi-scale coordinate descent (fast, ~15 ms total, 0 extra deps)
    best_ax, best_ay, best_loss = 0.0, 0.0, 1e9
    for ax in np.linspace(-0.95, 0.95, 25):
        for ay in np.linspace(-0.95, 0.95, 25):
            val = eval_normal(float(ax), float(ay))
            if val < best_loss:
                best_ax, best_ay, best_loss = float(ax), float(ay), val

    for step in (0.08, 0.03, 0.01, 0.003, 0.001):
        improved = True
        while improved:
            improved = False
            for dax, day in ((step, 0), (-step, 0), (0, step), (0, -step)):
                val = eval_normal(best_ax + dax, best_ay + day)
                if val < best_loss - 1e-9:
                    best_ax += dax
                    best_ay += day
                    best_loss = val
                    improved = True

    s2 = best_ax * best_ax + best_ay * best_ay
    n = np.array([math.sin(best_ax), math.sin(best_ay), math.cos(math.sqrt(s2))], dtype=np.float64)
    n /= np.linalg.norm(n)

    # Intersect all rays with n . X = 1, then scale by camera height H_cm
    unit_quads = [rays / (rays @ n)[:, None] for rays in rays_list]
    mean_unit_side = float(np.mean([
        np.linalg.norm(q[(j + 1) % 4] - q[j])
        for q in unit_quads for j in range(4)
    ]))
    cam_height_cm = tag_cm / max(1e-6, mean_unit_side)
    cam_tilt_deg = float(math.degrees(math.acos(np.clip(abs(n[2]), -1.0, 1.0))))

    # Build orthonormal 2D basis (ex, ey) on the floor plane aligned with camera X/Y
    cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ex = cam_right - np.dot(cam_right, n) * n
    if np.linalg.norm(ex) < 1e-4:
        ex = np.array([0.0, 1.0, 0.0], dtype=np.float64) - n[1] * n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    ey /= np.linalg.norm(ey)

    # Project all 3D floor points into raw plane coordinates (cm)
    raw_cm_pts: List[np.ndarray] = []
    all_pix: List[np.ndarray] = []
    for u_pts, q in zip(undist_list, unit_quads):
        pts3d_cm = q * cam_height_cm
        xy_cm = np.column_stack([pts3d_cm @ ex, pts3d_cm @ ey])
        raw_cm_pts.append(xy_cm)
        all_pix.append(u_pts)

    stacked_cm = np.vstack(raw_cm_pts)
    min_xy = stacked_cm.min(axis=0)
    max_xy = stacked_cm.max(axis=0)
    floor_w_cm = float(max(10.0, max_xy[0] - min_xy[0]))
    floor_h_cm = float(max(10.0, max_xy[1] - min_xy[1]))

    # Shift origin so observed floor spans [0..floor_w_cm, 0..floor_h_cm]
    shifted_cm = stacked_cm - min_xy
    stacked_pix = np.vstack(all_pix)

    H_pix_to_cm, _ = cv2.findHomography(stacked_pix, shifted_cm, 0)
    H_pix_to_cm /= H_pix_to_cm[2, 2]
    H_cm_to_pix = np.linalg.inv(H_pix_to_cm)
    H_cm_to_pix /= H_cm_to_pix[2, 2]

    proj_cm = cv2.perspectiveTransform(stacked_pix.reshape(-1, 1, 2), H_pix_to_cm).reshape(-1, 2)
    rms_cm = float(np.sqrt(np.mean(np.sum((proj_cm - shifted_cm) ** 2, axis=1))))

    poly_cm = np.array([[0.0, 0.0], [floor_w_cm, 0.0], [floor_w_cm, floor_h_cm], [0.0, floor_h_cm]], dtype=np.float64)
    poly_px = cv2.perspectiveTransform(poly_cm.reshape(-1, 1, 2), H_cm_to_pix).reshape(-1, 2)

    tag_floor_cm = {}
    tag_camera_px = {}
    for idx, (u_pts, cm_q) in enumerate(zip(undist_list, raw_cm_pts)):
        c_px = u_pts.mean(axis=0)
        c_cm = cm_q.mean(axis=0) - min_xy
        tag_camera_px[str(idx)] = [round(float(c_px[0]), 2), round(float(c_px[1]), 2)]
        tag_floor_cm[str(idx)] = [round(float(c_cm[0]), 2), round(float(c_cm[1]), 2)]

    return FloorExtrinsics(
        mock=mock,
        firmware=fw,
        intrinsics_used=intrinsics is not None,
        camera_w=cam_w,
        camera_h=cam_h,
        rotate_mode=rotate_mode,
        floor_w_cm=round(floor_w_cm, 2),
        floor_h_cm=round(floor_h_cm, 2),
        tag_ids=[DEFAULT_TAG_ID],
        mobile_tag_white_mm=DEFAULT_WHITE_MM,
        mobile_tag_black_mm=black_mm,
        tag_floor_cm=tag_floor_cm,
        tag_camera_px=tag_camera_px,
        H_pix_to_cm=H_pix_to_cm.tolist(),
        H_cm_to_pix=H_cm_to_pix.tolist(),
        floor_poly_px=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in poly_px],
        reprojection_rms_cm=round(rms_cm, 4),
        camera_height_cm=round(cam_height_cm, 2),
        camera_tilt_deg=round(cam_tilt_deg, 2),
        notes=f"Calibrated via {len(placements_corners_px)} guided mobile floor placements (64mm tag).",
    )


# =============================================================================
#  Mock tilted floor with mobile phone moved across waypoints
# =============================================================================
def _mock_mobile_floor_view(
    cam_w: int,
    cam_h: int,
    waypoint_px: Tuple[int, int],
    white_mm: float,
    black_mm: float,
    intrinsics: Optional[CameraIntrinsics],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Render a virtual floor at 95cm height / 30 deg tilt with phone at waypoint_px."""
    K = intrinsics.K() if intrinsics is not None else np.array(
        [[295.0, 0.0, cam_w * 0.5], [0.0, 295.0, cam_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    # True camera pose: tilted 35 deg downward around X, height 60 cm above floor Z=0
    tilt = math.radians(35.0)
    R = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(tilt), math.sin(tilt)], [0.0, -math.sin(tilt), math.cos(tilt)]])
    # Floor plane in camera coords: normal n = R @ [0,0,1], height = 60 cm
    n_true = R @ np.array([0.0, 0.0, 1.0])
    ex = R @ np.array([1.0, 0.0, 0.0])
    ey = R @ np.array([0.0, 1.0, 0.0])

    # Project desired waypoint pixel onto the true floor plane to find phone center (cm)
    ray = np.linalg.inv(K) @ np.array([waypoint_px[0], waypoint_px[1], 1.0], dtype=np.float64)
    p3_cm = ray * (60.0 / float(np.dot(ray, n_true)))
    cx_cm, cy_cm = float(np.dot(p3_cm, ex)), float(np.dot(p3_cm, ey))

    # Build a phone screen canvas showing the 72mm white / 64mm black TAG36H11 ID 0
    phone_w_cm, phone_h_cm = 7.4, 14.5
    px_per_cm = 40.0
    pw, ph = int(round(phone_w_cm * px_per_cm)), int(round(phone_h_cm * px_per_cm))
    phone = np.full((ph, pw), 25, dtype=np.uint8)
    w_px = int(round((white_mm / 10.0) * px_per_cm))
    b_px = int(round((black_mm / 10.0) * px_per_cm))
    wx0, wy0 = (pw - w_px) // 2, (ph - w_px) // 2
    bx0, by0 = (pw - b_px) // 2, (ph - b_px) // 2
    phone[wy0:wy0 + w_px, wx0:wx0 + w_px] = 248
    phone[by0:by0 + b_px, bx0:bx0 + b_px] = tag_image(DEFAULT_TAG_ID, b_px)

    # 3D corners of the phone image on the floor plane -> project to camera pixels
    hw, hh = phone_w_cm * 0.5, phone_h_cm * 0.5
    p_corners_3d = np.array([
        p3_cm - hw * ex - hh * ey,
        p3_cm + hw * ex - hh * ey,
        p3_cm + hw * ex + hh * ey,
        p3_cm - hw * ex + hh * ey,
    ], dtype=np.float64)
    proj = (K @ p_corners_3d.T).T
    dst_pts = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
    src_pts = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    H_p2c = cv2.getPerspectiveTransform(src_pts, dst_pts)

    floor_bg = np.full((cam_h, cam_w), 110, dtype=np.uint8)
    cam_img = cv2.warpPerspective(phone, H_p2c, (cam_w, cam_h), dst=floor_bg, borderMode=cv2.BORDER_TRANSPARENT)
    cam_img = cv2.GaussianBlur(cam_img, (3, 3), 0.45)

    tags = detect_tags_cv(cam_img)
    if DEFAULT_TAG_ID not in tags:
        return cam_img, None
    return cam_img, np.array(tags[DEFAULT_TAG_ID]["corners"], dtype=np.float64).reshape(4, 2)


def run_extrinsics_calibration(args: argparse.Namespace) -> int:
    if args.generate_mobile_tag:
        png_p, html_p = generate_mobile_tag_assets(
            Path(args.generate_mobile_tag), white_mm=args.white_mm, black_mm=args.black_mm
        )
        print(f"[extrinsics] Generated mobile floor marker -> {png_p} and {html_p}")
        if not args.mock and not args.run_after_tag:
            return 0

    intr = CameraIntrinsics.load(Path(args.intrinsics)) if Path(args.intrinsics).exists() else None
    if intr is None:
        print("[extrinsics] WARNING: config/camera_intrinsics.json not found; using default OV5640 focal length.")
    rotate_mode, cam_w, cam_h = _resolve_rotate_mode(args.rotate, intr)
    out_path = Path(args.output)
    waypoints = _guided_waypoints(cam_w, cam_h, args.points)

    if args.mock:
        placements: List[np.ndarray] = []
        for idx, wp in enumerate(waypoints):
            gray, crn = _mock_mobile_floor_view(cam_w, cam_h, wp, args.white_mm, args.black_mm, intr)
            if crn is None:
                raise RuntimeError(f"Mock mobile tag not detected at waypoint {idx+1} {wp}.")
            placements.append(crn)
            if not args.headless:
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                cv2.circle(vis, wp, 10, (0, 220, 255), 2)
                cv2.polylines(vis, [np.int32(crn)], True, (0, 255, 0), 2)
                cv2.imshow(WIN, cv2.resize(vis, (cam_w * 2, cam_h * 2), interpolation=cv2.INTER_NEAREST))
                cv2.waitKey(200)
        if not args.headless:
            cv2.destroyAllWindows()

        ext = solve_floor_from_mobile_placements(
            placements, args.black_mm, cam_w, cam_h, rotate_mode, intr, mock=True, fw="mock"
        )
        ext.save(out_path)
        print(f"[extrinsics] Saved {out_path} (mock, {len(placements)} mobile points, "
              f"floor={ext.floor_w_cm}x{ext.floor_h_cm} cm, height={ext.camera_height_cm} cm, "
              f"tilt={ext.camera_tilt_deg} deg, RMS={ext.reprojection_rms_cm:.4f} cm)")
        if not args.no_build:
            fw_path = build_deployed_firmware(
                intrinsics_path=Path(args.intrinsics),
                extrinsics_path=out_path,
                core_path=Path(args.core),
            )
            print(f"[extrinsics] Auto-rebuilt firmware -> {fw_path}")
        return 0

    # Real USB guided placement across M points
    # Ensure mobile tag assets exist in config/mobile_tag so user can open them on phone
    generate_mobile_tag_assets(PROJECT_ROOT / "config" / "mobile_tag", white_mm=args.white_mm, black_mm=args.black_mm)

    port = args.port or find_openmv_port()
    if not port:
        raise SystemExit("ERROR: No OpenMV detected on USB. Connect camera or use --mock.")

    worker = _TagStreamWorker(port, rotate_mode, DEFAULT_TAG_ID)
    worker.start()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    placements = []
    wp_idx = 0
    steady_since = 0.0
    play_attention_cue()
    print(f"[extrinsics] Open config/mobile_tag/mobile_tag.html on your phone ({args.white_mm:.0f}mm white / {args.black_mm:.0f}mm black).")
    print(f"[extrinsics] Move the phone flat on the floor to each of the {len(waypoints)} guided points.")
    print("[extrinsics] Keys: SPACE=capture point | S=finish early (>=3 pts) | R=reset | Q=quit")

    saved_ext: Optional[FloorExtrinsics] = None
    try:
        while True:
            with worker.lock:
                prev = None if worker.preview is None else worker.preview.copy()
                hist = list(worker.history)
                status, err, fps, fw = worker.status, worker.error, worker.fps, worker.fw

            vis = cv2.cvtColor(prev, cv2.COLOR_GRAY2BGR) if prev is not None else np.zeros((cam_h, cam_w, 3), np.uint8)
            now = time.monotonic()
            recent = [h for h in hist if now - h[0] < 0.8]

            # Draw already captured points in green
            for p_idx, p_crn in enumerate(placements):
                pc = np.int32(p_crn.mean(axis=0))
                cv2.circle(vis, tuple(pc), 6, (0, 220, 0), -1)
                cv2.putText(vis, str(p_idx + 1), (pc[0] + 5, pc[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

            # Draw current guided target waypoint
            cur_wp = list(waypoints[wp_idx])
            pulse = 12 + int(4 * math.sin(now * 6.0))
            cv2.circle(vis, tuple(cur_wp), pulse, (0, 180, 255), 2)
            cv2.drawMarker(vis, tuple(cur_wp), (0, 220, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(vis, f"P{wp_idx+1}", (cur_wp[0] + 10, cur_wp[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

            tag_ready = False
            med_crn: Optional[np.ndarray] = None
            if len(recent) >= 4:
                c_stack = np.array([h[2] for h in recent[-6:]])
                med_crn = np.median(c_stack, axis=0)
                med_ctr = med_crn.mean(axis=0)
                dist_wp = float(np.linalg.norm(med_ctr - np.array(cur_wp, dtype=np.float64)))
                cv2.polylines(vis, [np.int32(med_crn)], True, (0, 255, 0), 2)
                if dist_wp <= max(cam_w, cam_h) * 0.28:
                    tag_ready = True
                    if steady_since == 0.0:
                        steady_since = now
                else:
                    steady_since = 0.0
            else:
                steady_since = 0.0

            disp = cv2.resize(vis, (cam_w * 2, cam_h * 2), interpolation=cv2.INTER_NEAREST)
            cv2.putText(disp, f"MOVIL PUNTO {wp_idx+1}/{len(waypoints)} | {status} {fps:.0f}FPS",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 220, 255), 2)
            if tag_ready:
                msg = "TAG OK: MANTEN QUIETO o ESPACIO"
            elif med_crn is not None:
                msg = "TAG VISTO: acerca al circulo o pulsa ESPACIO"
            else:
                msg = "Mueve al circulo (N=acercar punto | S=terminar)"
            cv2.putText(disp, msg, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0) if tag_ready else (200, 200, 200), 1)
            if err:
                cv2.putText(disp, err[:48], (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 60, 255), 1)
            cv2.putText(disp, "SPACE:capturar  N/F:acercar/alejar  S:fin(>=3)  Q:salir",
                        (10, cam_h * 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
            cv2.imshow(WIN, disp)

            auto_trigger = args.auto and tag_ready and steady_since > 0 and (now - steady_since >= 1.1)
            k = cv2.waitKey(25) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                return 1
            if k in (ord("n"), ord("N")):
                waypoints[wp_idx] = (cur_wp[0], min(cam_h - 24, cur_wp[1] + 22))
            elif k in (ord("f"), ord("F")):
                waypoints[wp_idx] = (cur_wp[0], max(24, cur_wp[1] - 22))
            elif k in (ord("r"), ord("R")):
                placements.clear()
                wp_idx = 0
                steady_since = 0.0
                worker.clear_history()
                play_attention_cue()
            elif (k == ord(" ") or auto_trigger) and med_crn is not None:
                placements.append(med_crn.copy())
                steady_since = 0.0
                worker.clear_history()
                play_attention_cue(1040, 100)
                print(f"[extrinsics] Captured mobile point {len(placements)}/{len(waypoints)}")
                if len(placements) >= len(waypoints):
                    saved_ext = solve_floor_from_mobile_placements(
                        placements, args.black_mm, cam_w, cam_h, rotate_mode, intr, mock=False, fw=fw
                    )
                    break
                wp_idx += 1
            elif k in (ord("s"), ord("S")) and len(placements) >= 3:
                saved_ext = solve_floor_from_mobile_placements(
                    placements, args.black_mm, cam_w, cam_h, rotate_mode, intr, mock=False, fw=fw
                )
                break
    finally:
        worker.stop()
        worker.join(timeout=3.0)
        cv2.destroyAllWindows()

    if saved_ext is None:
        return 1

    saved_ext.save(out_path)
    print(f"[extrinsics] Saved {out_path} ({len(placements)} points, floor={saved_ext.floor_w_cm}x{saved_ext.floor_h_cm} cm, "
          f"height={saved_ext.camera_height_cm} cm, tilt={saved_ext.camera_tilt_deg} deg, RMS={saved_ext.reprojection_rms_cm:.4f} cm)")
    if not args.no_build:
        fw_path = build_deployed_firmware(
            intrinsics_path=Path(args.intrinsics),
            extrinsics_path=out_path,
            core_path=Path(args.core),
        )
        print(f"[extrinsics] Auto-rebuilt firmware -> {fw_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate-mobile-tag", default=None, help="directory to generate phone tag PNG + HTML")
    ap.add_argument("--run-after-tag", action="store_true")
    ap.add_argument("--white-mm", type=float, default=DEFAULT_WHITE_MM, help="white quiet-zone side on phone (mm)")
    ap.add_argument("--black-mm", type=float, default=DEFAULT_BLACK_MM, help="black AprilTag side on phone (mm)")
    ap.add_argument("--points", type=int, default=5, help="number of guided floor waypoints (>= 3)")
    ap.add_argument("--intrinsics", default=str(DEFAULT_INTRINSICS_PATH))
    ap.add_argument("--rotate", choices=["cw", "ccw", "none"], default=None)
    ap.add_argument("--port", default=None)
    ap.add_argument("--mock", action="store_true", help="virtual floor with mobile tag (no hardware)")
    ap.add_argument("--headless", action="store_true", help="no GUI window (only with --mock)")
    ap.add_argument("--auto", action="store_true", help="auto-capture when phone holds steady on waypoint")
    ap.add_argument("--output", default=str(DEFAULT_EXTRINSICS_PATH))
    ap.add_argument("--core", default=str(PROJECT_ROOT / "openmv_firmware" / "deployed_main.py"))
    ap.add_argument("--no-build", action="store_true", help="do not auto-rebuild deployed_main.py")
    args = ap.parse_args()
    if args.points < 3:
        ap.error("--points must be >= 3")
    if args.headless and not args.mock:
        ap.error("--headless requires --mock")
    return run_extrinsics_calibration(args)


if __name__ == "__main__":
    sys.exit(main())
