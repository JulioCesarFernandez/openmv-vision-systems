#!/usr/bin/env python3
"""Interactive SAR & Obstacle 2D Metric Floor Radar (Step 2 Deployment App).

Connects to the calibrated OpenMV Cam H7 Plus (or ``--mock`` simulator),
runs the modular 3-section firmware with SAR blob tracking + floor obstacle
detection, and displays a synchronized two-panel interactive interface:

  Left panel  : Live camera view (upscaled 2x) with calibrated floor polygon,
                SAR target bbox + (x_cm, y_cm), and detected obstacle bboxes.
  Right panel : Top-down 2D metric floor radar map (in cm) showing:
                  - Calibrated floor zone & 5 cm grid
                  - Interactive Rover/Origin point (left-click to move)
                  - SAR target position, confidence, trajectory trail & vector
                  - Obstacles with estimated metric footprint (cm) & clearances
                  - Corridor collision check ("PATH CLEAR" / "PATH BLOCKED")

Interactive keys
----------------
  Left-Click (radar) : Set Rover/Origin reference point (Right-Click resets)
  B                  : Capture empty-floor background (switches to bg_diff mode)
  O                  : Toggle obstacle mode (scene auto-contrast vs bg_diff)
  V                  : Toggle live camera preview vs snapshot + max-FPS telemetry
  I                  : Cycle image filter (none, clahe, mean, gaussian, temporal)
  E                  : Cycle manual exposure preset (auto+boost, 160ms, 210ms, 280ms)
  C                  : Clear SAR trajectory trail
  + / -              : Zoom radar view in / out
  Q / ESC            : Quit

Usage
-----
  venv/bin/python evaluation/sar_floor_radar.py
  venv/bin/python evaluation/sar_floor_radar.py --mock --headless --max-seconds 3 --dump-frame scratch/radar_mock.png
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

os.environ.setdefault("DISPLAY", ":0.0")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.firmware_builder import (  # noqa: E402
    _load_extrinsics_params,
    _load_intrinsics_params,
    _render_extrinsics_section,
    _render_intrinsics_section,
)
from evaluation.fov_config import (  # noqa: E402
    DEFAULT_EXTRINSICS_PATH,
    DEFAULT_FOV_PATH,
    DEFAULT_INTRINSICS_PATH,
)
from evaluation.mock_openmv import run_mock_script  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, patch_constants  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WIN_NAME = "SAR-EDGE-FORGE | Interactive Floor Radar (SAR + Obstacles)"

FILTERS = ("none", "clahe", "mean", "gaussian", "temporal")
EXPOSURE_PRESETS_US = (0, 160000, 210000, 280000)
OBS_MODES = ("scene", "bg_diff")


# =============================================================================
#  3-Section Firmware Builder for SAR + Obstacles + On-demand/Live Preview
# =============================================================================
_RADAR_VISION_CORE = """# [SECTION: VISION_CORE]
OBS_MODE = "scene"  # "scene" (works immediately) or "bg_diff" (after empty floor capture)
STREAM_LIVE = True
PREVIEW_EVERY = 2
PREVIEW_QUALITY = 38
OBS_MIN_PX = 55

import ubinascii

temporal_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.RGB565)
temporal_fb.replace(_init_img)
bg_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.RGB565)
bg_fb.replace(_init_img)
work_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.RGB565)

CORE_THRESH = [(16, 90, 18, 127, -4, 127)]
SMOKE_THRESH = [(12, 92, 13, 127, -10, 127)]
TRACK_THRESH = [(10, 96, 13, 127, -12, 127)]

CORE_MIN_PX = 20
SMOKE_MIN_PX = 28
MERGE_MARGIN = 12
MIN_DENSITY = 0.25
MAX_ASPECT = 3.20
USE_KINEMATIC_GATE = True
GATE_RADIUS_SQ = 1936
CONFIRM_FRAMES = 1
USE_TEMPORAL_BLEND = False
BLEND_ALPHA = 210
STRIDE_X = 2
STRIDE_Y = 1
ADAPTIVE_L_BOOST = True

track_active = False
track_hits = 0
blend_streak = 0
track_cx = -1.0
track_cy = -1.0
track_vx = 0.0
track_vy = 0.0

clock = time.clock()
frame_count = 0


def _emit_jpeg(img_ref):
    try:
        try:
            jpg = img_ref.compressed(quality=PREVIEW_QUALITY)
        except Exception:
            jpg = img_ref.to_jpeg(quality=PREVIEW_QUALITY, copy=True)
        b64 = ubinascii.b2a_base64(jpg).decode("ascii").replace("\\n", "")
        print("FRAME:" + b64)
    except Exception:
        pass


def _blob_ok(b, img_ref):
    w = b.w()
    h = b.h()
    if w < 4 or h < 4 or w > (IMG_W * 2) // 3 or h > (IMG_H * 2) // 3:
        return False
    asp = (w / float(h)) if w >= h else (h / float(w))
    if asp > MAX_ASPECT:
        return False
    if b.density() < MIN_DENSITY:
        return False
    if img_ref.get_statistics(roi=b.rect()).l_mean() > 88:
        return False
    return True


def _score_blob(b, pred_x, pred_y, has_pred, is_core):
    px = b.pixels()
    dens = b.density()
    score = px * (0.5 + dens)
    if is_core:
        score *= 1.35
    if has_pred:
        dx = b.cx() - pred_x
        dy = b.cy() - pred_y
        dist_sq = dx * dx + dy * dy
        if USE_KINEMATIC_GATE and dist_sq > GATE_RADIUS_SQ:
            score *= 0.25
        else:
            score *= 1.0 + 0.6 / (1.0 + dist_sq * 0.002)
    return score


def _overlaps_sar(bx, by, bw, bh, sx, sy, sw, sh):
    if sw <= 0 or sh <= 0:
        return False
    bcx = bx + bw * 0.5
    bcy = by + bh * 0.5
    if (sx - 6) <= bcx <= (sx + sw + 6) and (sy - 6) <= bcy <= (sy + sh + 6):
        return True
    ix0 = max(bx, sx - 4)
    iy0 = max(by, sy - 4)
    ix1 = min(bx + bw, sx + sw + 4)
    iy1 = min(by + bh, sy + sh + 4)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter > (0.22 * max(1, bw * bh))


def _detect_obstacles(img_ref, l_floor, sar_rect):
    sx, sy, sw, sh = sar_rect
    if OBS_MODE == "bg_diff":
        work_fb.replace(img_ref)
        work_fb.difference(bg_fb)
        obs_thresh = [(13, 100, -128, 127, -128, 127)]
        src = work_fb
    else:
        lf = int(l_floor)
        dark_hi = max(4, min(32, lf - 10))
        bright_lo = min(96, lf + 18)
        obs_thresh = [
            (0, dark_hi, -128, 127, -128, 127),
            (bright_lo, 100, -128, 127, -128, 127),
            (5, 95, -128, -14, -128, 127),
            (5, 95, -128, 127, 18, 127),
            (5, 95, -128, 127, -128, -16),
        ]
        src = img_ref

    oblobs = src.find_blobs(
        obs_thresh,
        roi=_ACTIVE_ROI,
        x_stride=2,
        y_stride=2,
        pixels_threshold=OBS_MIN_PX,
        area_threshold=OBS_MIN_PX,
        merge=True,
        margin=2,
    )
    out = []
    for ob in oblobs:
        bx, by, bw, bh = ob.rect()
        if bw < 6 or bh < 6:
            continue
        if bw > int(IMG_W * 0.65) and bh > int(IMG_H * 0.65):
            continue
        if ob.density() < 0.18:
            continue
        if _overlaps_sar(bx, by, bw, bh, sx, sy, sw, sh):
            continue
        ocx = ob.cx()
        ocy = min(IMG_H - 1, by + int(bh * 0.72))
        ox_cm, oy_cm = pixel_to_cm(ocx, ocy)
        lx_cm, ly_cm = pixel_to_cm(bx, ocy)
        rx_cm, ry_cm = pixel_to_cm(bx + bw, ocy)
        w_cm = math.sqrt((rx_cm - lx_cm) ** 2 + (ry_cm - ly_cm) ** 2)
        r_cm = max(1.0, min(25.0, w_cm * 0.5))
        out.append((bw * bh, ocx, ocy, bx, by, bw, bh, ox_cm, oy_cm, r_cm))
        if len(out) >= 12:
            break
    out.sort(key=lambda t: t[0], reverse=True)
    return out[:6]


_emit_jpeg(_init_img)

while True:
    clock.tick()
    img = sensor.snapshot()

    if IMAGE_FILTER == "clahe":
        img.histeq(adaptive=True, clip_limit=2.5)
    elif IMAGE_FILTER == "mean":
        img.mean(1)
    elif IMAGE_FILTER == "gaussian":
        img.gaussian(1)
    elif IMAGE_FILTER == "temporal" or USE_TEMPORAL_BLEND:
        img.blend(temporal_fb, alpha=160 if IMAGE_FILTER == "temporal" else BLEND_ALPHA)
        temporal_fb.replace(img)

    if STREAM_LIVE and (frame_count % PREVIEW_EVERY == 0):
        _emit_jpeg(img)

    st_all = img.get_statistics(roi=_ACTIVE_ROI)
    l_mean = st_all.l_mean()

    pred_x = track_cx + track_vx
    pred_y = track_cy + track_vy
    has_pred = track_active

    blobs = img.find_blobs(
        CORE_THRESH,
        roi=_ACTIVE_ROI,
        x_stride=STRIDE_X,
        y_stride=STRIDE_Y,
        pixels_threshold=CORE_MIN_PX,
        area_threshold=CORE_MIN_PX,
        merge=True,
        margin=MERGE_MARGIN,
    )
    valid = [b for b in blobs if _blob_ok(b, img)]
    is_core_hit = len(valid) > 0

    if not valid:
        smoke_thresh = SMOKE_THRESH
        if ADAPTIVE_L_BOOST and l_mean > 50:
            smoke_thresh = [(20, 96, max(8, 13 - 2), 127, -12, 127)]
        roi_box = _ACTIVE_ROI
        if has_pred:
            rx0, ry0 = _ACTIVE_ROI[0], _ACTIVE_ROI[1]
            rx1, ry1 = rx0 + _ACTIVE_ROI[2], ry0 + _ACTIVE_ROI[3]
            rx = max(rx0, int(pred_x) - 55)
            ry = max(ry0, int(pred_y) - 55)
            rw = min(rx1 - rx, 110)
            rh = min(ry1 - ry, 110)
            if rw > 20 and rh > 20:
                roi_box = (rx, ry, rw, rh)
        sblobs = img.find_blobs(
            smoke_thresh,
            roi=roi_box,
            x_stride=STRIDE_X,
            y_stride=STRIDE_Y,
            pixels_threshold=SMOKE_MIN_PX,
            area_threshold=SMOKE_MIN_PX,
            merge=True,
            margin=MERGE_MARGIN,
        )
        valid = [b for b in sblobs if _blob_ok(b, img)]

    if not valid and has_pred and track_hits >= 2:
        rx0, ry0 = _ACTIVE_ROI[0], _ACTIVE_ROI[1]
        rx1, ry1 = rx0 + _ACTIVE_ROI[2], ry0 + _ACTIVE_ROI[3]
        rx = max(rx0, int(pred_x) - 32)
        ry = max(ry0, int(pred_y) - 32)
        rw = min(rx1 - rx, 64)
        rh = min(ry1 - ry, 64)
        if rw > 16 and rh > 16:
            t_blobs = img.find_blobs(
                TRACK_THRESH,
                roi=(rx, ry, rw, rh),
                x_stride=1,
                y_stride=1,
                pixels_threshold=max(14, SMOKE_MIN_PX - 6),
                area_threshold=max(14, SMOKE_MIN_PX - 6),
                merge=True,
                margin=MERGE_MARGIN,
            )
            valid = [b for b in t_blobs if _blob_ok(b, img)]

    fps = clock.fps()
    sar_rect = (0, 0, 0, 0)
    sar_det = False
    sar_cx = -1
    sar_cy = -1
    sar_conf = 0.0
    sar_x_cm = 0.0
    sar_y_cm = 0.0

    if valid:
        if is_core_hit:
            temporal_fb.replace(img)
            blend_streak = 0
        best = max(valid, key=lambda b: _score_blob(b, pred_x, pred_y, has_pred, is_core_hit))
        cx = best.cx()
        cy = best.cy()
        sx, sy, sw, sh = best.rect()
        if track_active:
            track_vx = 0.5 * track_vx + 0.5 * (cx - track_cx)
            track_vy = 0.5 * track_vy + 0.5 * (cy - track_cy)
        else:
            track_vx = 0.0
            track_vy = 0.0
        track_cx = float(cx)
        track_cy = float(cy)
        track_hits += 1
        if track_hits >= CONFIRM_FRAMES or is_core_hit:
            track_active = True

        if track_active:
            sar_det = True
            sar_cx = cx
            sar_cy = cy
            sar_rect = (sx, sy, sw, sh)
            sar_conf = min(1.0, best.density() * (1.25 if is_core_hit else 0.95))
            sar_x_cm, sar_y_cm = pixel_to_cm(cx, cy)
    else:
        track_active = False
        track_hits = 0
        blend_streak = 0
        track_vx = 0.0
        track_vy = 0.0

    obs_list = _detect_obstacles(img, l_mean, sar_rect)
    obs_strs = []
    for _, ocx, ocy, bx, by, bw, bh, ox_cm, oy_cm, r_cm in obs_list:
        obs_strs.append(
            '[%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f]'
            % (ocx, ocy, bx, by, bw, bh, ox_cm, oy_cm, r_cm)
        )
    obs_json = "[" + ",".join(obs_strs) + "]"

    if sar_det:
        print(
            'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f,"x_cm":%.2f,"y_cm":%.2f,"l_mean":%.1f,"obs_mode":"%s","obstacles":%s}'
            % (
                fps, sar_cx, sar_cy,
                sar_rect[0], sar_rect[1], sar_rect[2], sar_rect[3],
                sar_conf, sar_x_cm, sar_y_cm, l_mean, OBS_MODE, obs_json,
            )
        )
    else:
        print(
            'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0,"l_mean":%.1f,"obs_mode":"%s","obstacles":%s}'
            % (fps, l_mean, OBS_MODE, obs_json)
        )

    frame_count += 1
    if frame_count % 100 == 0:
        gc.collect()
"""


def build_radar_firmware(
    intrinsics_path: Path = DEFAULT_INTRINSICS_PATH,
    extrinsics_path: Path = DEFAULT_EXTRINSICS_PATH,
    fov_path: Path = DEFAULT_FOV_PATH,
    image_filter: str = "none",
    exposure_us: int = 0,
    obs_mode: str = "scene",
    stream_live: bool = True,
) -> Tuple[str, Dict[str, object]]:
    """Assemble calibrated 3-section firmware with SAR + obstacle telemetry."""
    rot_mode, rot_cw, cam_w, cam_h, K, dist = _load_intrinsics_params(intrinsics_path, fov_path)
    H_pix_to_cm, floor_poly_px, floor_size_cm = _load_extrinsics_params(extrinsics_path, cam_w, cam_h)
    code = (
        _render_intrinsics_section(rot_mode, rot_cw, K, dist).rstrip()
        + "\n\n"
        + _render_extrinsics_section(H_pix_to_cm, floor_poly_px, floor_size_cm).rstrip()
        + "\n\n"
        + _RADAR_VISION_CORE
    )
    code = patch_constants(
        code,
        IMAGE_FILTER=image_filter,
        EXPOSURE_US=exposure_us,
        OBS_MODE=obs_mode,
        STREAM_LIVE=stream_live,
    )
    meta = {
        "rotate_mode": rot_mode,
        "rotate_cw": rot_cw,
        "cam_w": cam_w,
        "cam_h": cam_h,
        "H_pix_to_cm": np.asarray(H_pix_to_cm, dtype=np.float64),
        "floor_poly_px": np.asarray(floor_poly_px, dtype=np.float64),
        "floor_size_cm": floor_size_cm,
    }
    return code, meta


# =============================================================================
#  Geometry & Radar Math Helpers
# =============================================================================
@dataclass
class ObstacleObs:
    cx: int
    cy: int
    bbox: Tuple[int, int, int, int]
    x_cm: float
    y_cm: float
    r_cm: float


@dataclass
class RadarPacket:
    fps: float = 0.0
    detected: bool = False
    cx: int = -1
    cy: int = -1
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    conf: float = 0.0
    x_cm: float = 0.0
    y_cm: float = 0.0
    l_mean: float = 0.0
    obs_mode: str = "scene"
    obstacles: List[ObstacleObs] = field(default_factory=list)
    timestamp: float = 0.0


def parse_radar_telemetry(line: str) -> Optional[RadarPacket]:
    if not line.startswith("TELEMETRY:"):
        return None
    try:
        data = json.loads(line[len("TELEMETRY:"):])
    except json.JSONDecodeError:
        return None
    bbox_raw = data.get("bbox", [0, 0, 0, 0])
    bbox = tuple(int(v) for v in bbox_raw[:4]) if len(bbox_raw) >= 4 else (0, 0, 0, 0)
    obstacles: List[ObstacleObs] = []
    for item in data.get("obstacles", []):
        if isinstance(item, (list, tuple)) and len(item) >= 9:
            obstacles.append(
                ObstacleObs(
                    cx=int(item[0]),
                    cy=int(item[1]),
                    bbox=(int(item[2]), int(item[3]), int(item[4]), int(item[5])),
                    x_cm=float(item[6]),
                    y_cm=float(item[7]),
                    r_cm=float(item[8]),
                )
            )
    return RadarPacket(
        fps=float(data.get("fps", 0.0)),
        detected=bool(data.get("detected", False)),
        cx=int(data.get("cx", -1)),
        cy=int(data.get("cy", -1)),
        bbox=bbox,  # type: ignore[arg-type]
        conf=float(data.get("conf", 0.0)),
        x_cm=float(data.get("x_cm", 0.0)),
        y_cm=float(data.get("y_cm", 0.0)),
        l_mean=float(data.get("l_mean", 0.0)),
        obs_mode=str(data.get("obs_mode", "scene")),
        obstacles=obstacles,
        timestamp=time.monotonic(),
    )


def project_px_to_cm(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Project Nx2 pixel coords onto floor plane (Nx2 cm coords)."""
    pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ H.T
    den = hom[:, 2:3]
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    return hom[:, :2] / den


def point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    seg_sq = vx * vx + vy * vy
    if seg_sq < 1e-6:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_sq))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


# =============================================================================
#  Background OpenMV USB Stream Worker
# =============================================================================
class _RadarUsbWorker(threading.Thread):
    def __init__(self, port: Optional[str], firmware_code: str):
        super().__init__(daemon=True)
        self.port = port
        self.firmware_code = firmware_code
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.packet: Optional[RadarPacket] = None
        self.frame_bgr: Optional[np.ndarray] = None
        self.status = "Connecting to OpenMV..."
        self.error = ""
        self.line_count = 0

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            with OpenMVLink(self.port) as cam:
                self.port = cam.port
                with self.lock:
                    self.status = f"Booting {cam.port} (AEC ~1.5s)..."
                cam.start_script(self.firmware_code)
                for ln in cam.lines(timeout=None):
                    if self._stop.is_set():
                        break
                    if not ln:
                        continue
                    self.line_count += 1
                    if ln.startswith("FRAME:"):
                        try:
                            raw = base64.b64decode(ln[6:].strip())
                            arr = np.frombuffer(raw, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is not None:
                                with self.lock:
                                    self.frame_bgr = img
                        except Exception:
                            pass
                    elif ln.startswith("TELEMETRY:"):
                        pkt = parse_radar_telemetry(ln)
                        if pkt is not None:
                            with self.lock:
                                self.packet = pkt
                                self.status = f"LIVE USB ({self.port})"
        except OpenMVError as e:
            with self.lock:
                self.error = str(e)
                self.status = f"USB error: {e}"
        except Exception as e:
            with self.lock:
                self.error = str(e)
                self.status = f"Error: {e}"


# =============================================================================
#  Mock OpenMV Radar Simulator (runs actual firmware in mock_openmv)
# =============================================================================
class _RadarMockStream(threading.Thread):
    """Runs the compiled MicroPython firmware continuously in mock_openmv."""

    def __init__(self, firmware_code: str, cam_w: int, cam_h: int, rot_cw: bool, bg_diff: bool):
        super().__init__(daemon=True)
        self.firmware_code = firmware_code
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.rot_cw = rot_cw
        self.bg_diff = bg_diff
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.packet: Optional[RadarPacket] = None
        self.frame_bgr: Optional[np.ndarray] = None
        self.status = "MOCK Simulator"
        self.t0 = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def _gen_frame(self, idx: int) -> Tuple[np.ndarray, None]:
        frame = np.full((self.cam_h, self.cam_w, 3), (105, 108, 112), dtype=np.uint8)
        rng = np.random.default_rng(1000 + (idx % 200))
        noise = rng.normal(0.0, 2.5, frame.shape).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # First snapshot initializes bg_fb cleanly as empty floor if bg_diff requested
        if idx == 0 and self.bg_diff:
            return frame, None
        t = idx * 0.08
        # Two physical obstacles on the floor (dark box + blue bottle cap/block)
        cv2.rectangle(frame, (108, 222), (132, 244), (24, 24, 28), -1)
        ox2 = int(146 + 8 * math.sin(t * 0.6))
        cv2.circle(frame, (ox2, 260), 10, (165, 92, 32), -1, cv2.LINE_AA)
        # Moving orange SAR target traversing near/around obstacles
        sx = int(124 + 34 * math.sin(t))
        sy = int(238 + 26 * math.cos(t * 0.75))
        cv2.rectangle(frame, (sx - 11, sy - 9), (sx + 11, sy + 9), (20, 95, 248), -1)
        return frame, None

    def run(self) -> None:
        idx_box = [0]
        # Execute firmware step-by-step in chunks using run_mock_script so it streams continuously
        # while honoring live-stop. Each chunk runs 40 simulated frames at ~20 Hz.
        while not self._stop.is_set():
            def _next() -> Tuple[np.ndarray, None]:
                f, g = self._gen_frame(idx_box[0])
                idx_box[0] += 1
                time.sleep(0.03)
                return f, g

            res = run_mock_script(
                self.firmware_code,
                next_cam_frame=_next,
                max_snapshots=40,
                rotate_cw_expected=self.rot_cw,
            )
            for ln in res.stdout_lines:
                if self._stop.is_set():
                    break
                if ln.startswith("FRAME:"):
                    try:
                        raw = base64.b64decode(ln[6:].strip())
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None:
                            with self.lock:
                                self.frame_bgr = img
                    except Exception:
                        pass
                elif ln.startswith("TELEMETRY:"):
                    pkt = parse_radar_telemetry(ln)
                    if pkt is not None:
                        with self.lock:
                            self.packet = pkt


# =============================================================================
#  2D Metric Radar Canvas Renderer
# =============================================================================
class RadarViewport:
    """Converts between metric floor coordinates (cm) and right-panel pixels."""

    def __init__(self, x0: int, y0: int, size: int, floor_poly_cm: np.ndarray):
        self.x0 = x0
        self.y0 = y0
        self.size = size
        self.cx_cm = float(np.mean(floor_poly_cm[:, 0])) if len(floor_poly_cm) else 0.0
        self.cy_cm = float(np.mean(floor_poly_cm[:, 1])) if len(floor_poly_cm) else 0.0
        # Orient radar vertically so near-camera edge (poly[2:4]) is at BOTTOM and far edge (poly[0:2]) is at TOP.
        if len(floor_poly_cm) >= 4:
            y_far = 0.5 * float(floor_poly_cm[0, 1] + floor_poly_cm[1, 1])
            y_near = 0.5 * float(floor_poly_cm[2, 1] + floor_poly_cm[3, 1])
            self.y_sign = 1.0 if y_near >= y_far else -1.0
            x_left = 0.5 * float(floor_poly_cm[0, 0] + floor_poly_cm[3, 0])
            x_right = 0.5 * float(floor_poly_cm[1, 0] + floor_poly_cm[2, 0])
            self.x_sign = 1.0 if x_right >= x_left else -1.0
        else:
            self.x_sign = 1.0
            self.y_sign = -1.0
        span_x = float(np.ptp(floor_poly_cm[:, 0])) if len(floor_poly_cm) else 20.0
        span_y = float(np.ptp(floor_poly_cm[:, 1])) if len(floor_poly_cm) else 25.0
        self.half_span_cm = max(22.0, max(span_x, span_y) * 1.15)

    def zoom(self, factor: float) -> None:
        self.half_span_cm = max(12.0, min(140.0, self.half_span_cm * factor))

    def cm_to_px(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        scale = (self.size * 0.5) / self.half_span_cm
        px = self.x0 + self.size * 0.5 + self.x_sign * (x_cm - self.cx_cm) * scale
        py = self.y0 + self.size * 0.5 + self.y_sign * (y_cm - self.cy_cm) * scale
        return int(round(px)), int(round(py))

    def px_to_cm(self, px: int, py: int) -> Tuple[float, float]:
        scale = (self.size * 0.5) / self.half_span_cm
        x_cm = self.cx_cm + self.x_sign * (px - (self.x0 + self.size * 0.5)) / scale
        y_cm = self.cy_cm + self.y_sign * (py - (self.y0 + self.size * 0.5)) / scale
        return x_cm, y_cm

    def contains_px(self, px: int, py: int) -> bool:
        return self.x0 <= px <= self.x0 + self.size and self.y0 <= py <= self.y0 + self.size


def render_radar_dashboard(
    frame_bgr: Optional[np.ndarray],
    packet: Optional[RadarPacket],
    meta: Dict[str, object],
    viewport: RadarViewport,
    trail_cm: Deque[Tuple[float, float]],
    rover_cm: Tuple[float, float],
    status: str,
    image_filter: str,
    exposure_us: int,
    obs_mode: str,
    stream_live: bool,
) -> np.ndarray:
    cam_w = int(meta["cam_w"])  # type: ignore[arg-type]
    cam_h = int(meta["cam_h"])  # type: ignore[arg-type]
    H_pix_to_cm: np.ndarray = meta["H_pix_to_cm"]  # type: ignore[assignment]
    floor_poly_px: np.ndarray = meta["floor_poly_px"]  # type: ignore[assignment]
    floor_poly_cm = project_px_to_cm(H_pix_to_cm, floor_poly_px)

    # Left panel = 2x upscaled camera (480 x 640); Right panel = 640 x 640 radar
    left_w, left_h = cam_w * 2, cam_h * 2
    radar_s = left_h  # square radar
    header_h = 54
    footer_h = 72
    total_w = left_w + radar_s
    total_h = header_h + left_h + footer_h

    canvas = np.full((total_h, total_w, 3), (20, 22, 26), dtype=np.uint8)

    # ---- Left Panel: Camera View ----
    if frame_bgr is not None:
        cam_vis = cv2.resize(frame_bgr, (left_w, left_h), interpolation=cv2.INTER_LINEAR)
    else:
        cam_vis = np.full((left_h, left_w, 3), (32, 35, 42), dtype=np.uint8)
        cv2.putText(cam_vis, "Waiting for camera frame...", (60, left_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 190, 200), 2)

    sx_scale = left_w / float(cam_w)
    sy_scale = left_h / float(cam_h)

    # Calibrated floor polygon
    poly_draw = np.round(floor_poly_px * np.array([sx_scale, sy_scale])).astype(np.int32)
    cv2.polylines(cam_vis, [poly_draw], True, (210, 175, 45), 2, cv2.LINE_AA)

    if packet is not None:
        # Draw obstacles on camera
        for idx, ob in enumerate(packet.obstacles, start=1):
            bx, by, bw, bh = ob.bbox
            p0 = (int(bx * sx_scale), int(by * sy_scale))
            p1 = (int((bx + bw) * sx_scale), int((by + bh) * sy_scale))
            cv2.rectangle(cam_vis, p0, p1, (0, 165, 255), 2)
            cv2.circle(cam_vis, (int(ob.cx * sx_scale), int(ob.cy * sy_scale)), 4, (0, 165, 255), -1)
            cv2.putText(
                cam_vis,
                f"OBS#{idx} ({ob.x_cm:.1f},{ob.y_cm:.1f})cm",
                (p0[0], min(left_h - 6, p1[1] + 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 195, 255), 1, cv2.LINE_AA,
            )

        # Draw SAR target on camera
        if packet.detected:
            x, y, w, h = packet.bbox
            p0 = (int(x * sx_scale), int(y * sy_scale))
            p1 = (int((x + w) * sx_scale), int((y + h) * sy_scale))
            cv2.rectangle(cam_vis, p0, p1, (40, 240, 80), 3)
            cxp = (int(packet.cx * sx_scale), int(packet.cy * sy_scale))
            cv2.drawMarker(cam_vis, cxp, (40, 240, 80), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(
                cam_vis,
                f"SAR ({packet.x_cm:.1f},{packet.y_cm:.1f})cm c={packet.conf:.2f}",
                (max(4, p0[0]), max(22, p0[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 255, 100), 2, cv2.LINE_AA,
            )

    canvas[header_h:header_h + left_h, 0:left_w] = cam_vis

    # ---- Right Panel: 2D Top-Down Metric Floor Radar ----
    rx0, ry0 = left_w, header_h
    viewport.x0, viewport.y0, viewport.size = rx0, ry0, radar_s
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + radar_s - 1, ry0 + radar_s - 1), (14, 20, 22), -1)

    # 5 cm coordinate grid
    step_cm = 5.0 if viewport.half_span_cm <= 45.0 else 10.0
    g_min_x = math.floor((viewport.cx_cm - viewport.half_span_cm) / step_cm) * step_cm
    g_max_x = math.ceil((viewport.cx_cm + viewport.half_span_cm) / step_cm) * step_cm
    g_min_y = math.floor((viewport.cy_cm - viewport.half_span_cm) / step_cm) * step_cm
    g_max_y = math.ceil((viewport.cy_cm + viewport.half_span_cm) / step_cm) * step_cm

    gx = g_min_x
    while gx <= g_max_x + 1e-3:
        p_top = viewport.cm_to_px(gx, viewport.cy_cm + viewport.half_span_cm)
        p_bot = viewport.cm_to_px(gx, viewport.cy_cm - viewport.half_span_cm)
        is_axis = abs(gx) < 1e-3
        col = (60, 85, 85) if is_axis else (30, 42, 42)
        cv2.line(canvas, (p_top[0], ry0), (p_bot[0], ry0 + radar_s - 1), col, 2 if is_axis else 1)
        if rx0 + 18 <= p_top[0] <= rx0 + radar_s - 28 and (int(round(gx)) % 10 == 0 or step_cm == 5.0):
            cv2.putText(canvas, f"{gx:.0f}", (p_top[0] + 2, ry0 + radar_s - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (95, 130, 130), 1)
        gx += step_cm

    gy = g_min_y
    while gy <= g_max_y + 1e-3:
        p_l = viewport.cm_to_px(viewport.cx_cm - viewport.half_span_cm, gy)
        is_axis = abs(gy) < 1e-3
        col = (60, 85, 85) if is_axis else (30, 42, 42)
        cv2.line(canvas, (rx0, p_l[1]), (rx0 + radar_s - 1, p_l[1]), col, 2 if is_axis else 1)
        if ry0 + 16 <= p_l[1] <= ry0 + radar_s - 16 and (int(round(gy)) % 10 == 0 or step_cm == 5.0):
            cv2.putText(canvas, f"{gy:.0f}", (rx0 + 4, p_l[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (95, 130, 130), 1)
        gy += step_cm

    # Calibrated floor rectangle / quad in cm
    floor_pts_rad = np.array([viewport.cm_to_px(p[0], p[1]) for p in floor_poly_cm], dtype=np.int32)
    cv2.polylines(canvas, [floor_pts_rad], True, (210, 175, 45), 2, cv2.LINE_AA)

    # Trajectory trail of SAR
    if len(trail_cm) > 1:
        pts_tr = [viewport.cm_to_px(px, py) for (px, py) in trail_cm]
        for i in range(1, len(pts_tr)):
            cv2.line(canvas, pts_tr[i - 1], pts_tr[i], (30, 135, 55), 2, cv2.LINE_AA)

    # Rover / Origin marker
    rp = viewport.cm_to_px(rover_cm[0], rover_cm[1])
    cv2.circle(canvas, rp, 8, (255, 200, 60), 2, cv2.LINE_AA)
    cv2.circle(canvas, rp, 3, (255, 220, 90), -1)
    cv2.putText(canvas, f"ORIGIN ({rover_cm[0]:.1f},{rover_cm[1]:.1f})", (rp[0] + 10, rp[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 80), 1, cv2.LINE_AA)

    # Obstacles + clearance & path-block check
    path_blocked = False
    min_sar_obs_cm: Optional[float] = None
    scale_px_per_cm = (radar_s * 0.5) / viewport.half_span_cm

    if packet is not None:
        sar_ok = packet.detected
        for idx, ob in enumerate(packet.obstacles, start=1):
            op = viewport.cm_to_px(ob.x_cm, ob.y_cm)
            rad_px = max(8, int(round(ob.r_cm * scale_px_per_cm)))
            blocks = False
            if sar_ok:
                d_seg = point_to_segment_dist(
                    ob.x_cm, ob.y_cm, rover_cm[0], rover_cm[1], packet.x_cm, packet.y_cm
                )
                blocks = d_seg <= (ob.r_cm + 2.5)
                d_sar = math.hypot(ob.x_cm - packet.x_cm, ob.y_cm - packet.y_cm) - ob.r_cm
                if min_sar_obs_cm is None or d_sar < min_sar_obs_cm:
                    min_sar_obs_cm = d_sar
            if blocks:
                path_blocked = True
            col = (40, 50, 255) if blocks else (0, 165, 255)
            cv2.circle(canvas, op, rad_px + 6, (50, 60, 140) if blocks else (35, 70, 95), 1, cv2.LINE_AA)
            cv2.circle(canvas, op, rad_px, col, -1 if blocks else 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"OBS#{idx} ({ob.x_cm:.1f},{ob.y_cm:.1f})",
                (op[0] + rad_px + 4, op[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA,
            )

        # SAR target marker + vector arrow from origin
        if sar_ok:
            sp = viewport.cm_to_px(packet.x_cm, packet.y_cm)
            vec_col = (40, 80, 255) if path_blocked else (60, 245, 100)
            cv2.arrowedLine(canvas, rp, sp, vec_col, 2, cv2.LINE_AA, tipLength=0.06)
            cv2.circle(canvas, sp, 9, (40, 245, 90), -1, cv2.LINE_AA)
            cv2.circle(canvas, sp, 14, (40, 245, 90), 2, cv2.LINE_AA)
            d_tot = math.hypot(packet.x_cm - rover_cm[0], packet.y_cm - rover_cm[1])
            ang = math.degrees(math.atan2(packet.y_cm - rover_cm[1], packet.x_cm - rover_cm[0]))
            cv2.putText(
                canvas,
                f"SAR ({packet.x_cm:.1f},{packet.y_cm:.1f})cm",
                (sp[0] + 14, sp[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 110), 2, cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"d={d_tot:.1f}cm @ {ang:.0f}deg",
                (sp[0] + 14, sp[1] + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 245, 180), 1, cv2.LINE_AA,
            )

    # Radar top badge (Path status + span)
    cv2.rectangle(canvas, (rx0 + 8, ry0 + 8), (rx0 + radar_s - 8, ry0 + 44), (24, 30, 34), -1)
    if packet and packet.detected:
        clr_txt = (
            f"CLEARANCE: {min_sar_obs_cm:.1f} cm" if min_sar_obs_cm is not None else "NO OBSTACLES"
        )
        badge = f"PATH BLOCKED! | {clr_txt}" if path_blocked else f"PATH CLEAR | {clr_txt}"
        bcol = (50, 70, 255) if path_blocked else (60, 235, 100)
    else:
        badge = f"SCANNING FOR SAR... | Obstacles: {len(packet.obstacles) if packet else 0}"
        bcol = (0, 195, 255)
    cv2.putText(canvas, badge, (rx0 + 18, ry0 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, bcol, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"+/-{viewport.half_span_cm:.0f}cm (grid {step_cm:.0f}cm)",
                (rx0 + radar_s - 205, ry0 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 195, 195), 1, cv2.LINE_AA)

    # ---- Header Bar ----
    fps = packet.fps if packet else 0.0
    lmean = packet.l_mean if packet else 0.0
    exp_txt = "AUTO+BOOST" if exposure_us == 0 else f"{exposure_us // 1000}ms"
    cv2.putText(
        canvas,
        f"SAR-EDGE-FORGE FLOOR RADAR | {status} | FPS: {fps:.1f} | L={lmean:.0f} | ObsMode={obs_mode}",
        (14, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2, cv2.LINE_AA,
    )

    # ---- Footer Status & Key Help ----
    fy = header_h + left_h
    if packet and packet.detected:
        sar_line = (
            f"SAR POS: ({packet.x_cm:+.2f}, {packet.y_cm:+.2f}) cm | px=({packet.cx},{packet.cy}) | conf={packet.conf:.2f}"
        )
    else:
        sar_line = "SAR POS: not detected"
    obs_count = len(packet.obstacles) if packet else 0
    cv2.putText(canvas, f"{sar_line} | Obstacles: {obs_count} | Filter={image_filter} Exp={exp_txt} Live={stream_live}",
                (14, fy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 235, 210), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Click Radar=Set Origin (RightClick=Reset) | [B] Capture Empty Floor | [O] ObsMode | [V] Live | [I] Filter | [E] Exp | [C] Clear | [+/-] Zoom | [Q] Quit",
        (14, fy + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (165, 175, 190), 1, cv2.LINE_AA,
    )
    return canvas


# =============================================================================
#  Main Interactive Loop
# =============================================================================
def run_radar(
    port: Optional[str],
    mock: bool,
    headless: bool,
    max_seconds: float,
    dump_frame: Optional[str],
    intrinsics_path: Path,
    extrinsics_path: Path,
) -> int:
    image_filter = "none"
    exposure_us = 0
    obs_mode = "scene"
    stream_live = True

    code, meta = build_radar_firmware(
        intrinsics_path=intrinsics_path,
        extrinsics_path=extrinsics_path,
        image_filter=image_filter,
        exposure_us=exposure_us,
        obs_mode=obs_mode,
        stream_live=stream_live,
    )
    cam_w = int(meta["cam_w"])  # type: ignore[arg-type]
    cam_h = int(meta["cam_h"])  # type: ignore[arg-type]
    rot_cw = bool(meta["rotate_cw"])
    H_pix_to_cm: np.ndarray = meta["H_pix_to_cm"]  # type: ignore[assignment]
    floor_poly_px: np.ndarray = meta["floor_poly_px"]  # type: ignore[assignment]
    floor_poly_cm = project_px_to_cm(H_pix_to_cm, floor_poly_px)

    # Default Rover/Origin at bottom-center edge of calibrated floor polygon (closest to camera)
    default_rover = (
        float(np.mean(floor_poly_cm[2:4, 0])) if len(floor_poly_cm) >= 4 else 0.0,
        float(np.mean(floor_poly_cm[2:4, 1])) if len(floor_poly_cm) >= 4 else -10.0,
    )
    rover_cm = [default_rover[0], default_rover[1]]
    viewport = RadarViewport(cam_w * 2, 54, cam_h * 2, floor_poly_cm)
    trail_cm: Deque[Tuple[float, float]] = deque(maxlen=40)

    def _start_worker() -> object:
        fw, _ = build_radar_firmware(
            intrinsics_path=intrinsics_path,
            extrinsics_path=extrinsics_path,
            image_filter=image_filter,
            exposure_us=exposure_us,
            obs_mode=obs_mode,
            stream_live=stream_live,
        )
        if mock:
            w = _RadarMockStream(fw, cam_w, cam_h, rot_cw, bg_diff=(obs_mode == "bg_diff"))
        else:
            w = _RadarUsbWorker(port, fw)
        w.start()
        return w

    worker = _start_worker()

    if not headless:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

        def _on_mouse(event: int, mx: int, my: int, flags: int, _param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and viewport.contains_px(mx, my):
                xcm, ycm = viewport.px_to_cm(mx, my)
                rover_cm[0], rover_cm[1] = xcm, ycm
            elif event == cv2.EVENT_RBUTTONDOWN and viewport.contains_px(mx, my):
                rover_cm[0], rover_cm[1] = default_rover[0], default_rover[1]

        cv2.setMouseCallback(WIN_NAME, _on_mouse)

    t0 = time.monotonic()
    last_canvas: Optional[np.ndarray] = None
    last_pkt_ts = 0.0
    pkt: Optional[RadarPacket] = None

    try:
        while True:
            if max_seconds > 0 and (time.monotonic() - t0) >= max_seconds:
                break

            with worker.lock:  # type: ignore[attr-defined]
                pkt: Optional[RadarPacket] = worker.packet  # type: ignore[attr-defined]
                frame = None if worker.frame_bgr is None else worker.frame_bgr.copy()  # type: ignore[attr-defined]
                status: str = worker.status  # type: ignore[attr-defined]

            if pkt is not None and pkt.detected and pkt.timestamp > last_pkt_ts:
                last_pkt_ts = pkt.timestamp
                trail_cm.append((pkt.x_cm, pkt.y_cm))

            last_canvas = render_radar_dashboard(
                frame_bgr=frame,
                packet=pkt,
                meta=meta,
                viewport=viewport,
                trail_cm=trail_cm,
                rover_cm=(rover_cm[0], rover_cm[1]),
                status=status,
                image_filter=image_filter,
                exposure_us=exposure_us,
                obs_mode=obs_mode,
                stream_live=stream_live,
            )

            if headless:
                time.sleep(0.05)
                continue

            cv2.imshow(WIN_NAME, last_canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("c"), ord("C")):
                trail_cm.clear()
            elif key in (ord("+"), ord("="), ord("]")):
                viewport.zoom(0.8)
            elif key in (ord("-"), ord("_"), ord("[")):
                viewport.zoom(1.25)
            elif key in (ord("b"), ord("B")):
                obs_mode = "bg_diff"
                worker.stop()  # type: ignore[attr-defined]
                worker.join(timeout=2.0)  # type: ignore[attr-defined]
                worker = _start_worker()
            elif key in (ord("o"), ord("O")):
                obs_mode = OBS_MODES[(OBS_MODES.index(obs_mode) + 1) % len(OBS_MODES)]
                worker.stop()  # type: ignore[attr-defined]
                worker.join(timeout=2.0)  # type: ignore[attr-defined]
                worker = _start_worker()
            elif key in (ord("v"), ord("V")):
                stream_live = not stream_live
                worker.stop()  # type: ignore[attr-defined]
                worker.join(timeout=2.0)  # type: ignore[attr-defined]
                worker = _start_worker()
            elif key in (ord("i"), ord("I")):
                image_filter = FILTERS[(FILTERS.index(image_filter) + 1) % len(FILTERS)]
                worker.stop()  # type: ignore[attr-defined]
                worker.join(timeout=2.0)  # type: ignore[attr-defined]
                worker = _start_worker()
            elif key in (ord("e"), ord("E")):
                exposure_us = EXPOSURE_PRESETS_US[
                    (EXPOSURE_PRESETS_US.index(exposure_us) + 1) % len(EXPOSURE_PRESETS_US)
                ]
                worker.stop()  # type: ignore[attr-defined]
                worker.join(timeout=2.0)  # type: ignore[attr-defined]
                worker = _start_worker()

            # Check if window closed via X button (OpenCV Qt5 raises cv2.error when closed)
            try:
                if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        worker.stop()  # type: ignore[attr-defined]
        worker.join(timeout=3.0)  # type: ignore[attr-defined]
        if not headless:
            cv2.destroyAllWindows()

    if dump_frame and last_canvas is not None:
        out_p = Path(dump_frame)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), last_canvas)
        print(f"Saved dashboard snapshot: {out_p}")

    if pkt is not None:
        print(
            f"FINAL_TELEMETRY: detected={pkt.detected} pos=({pkt.x_cm:.2f},{pkt.y_cm:.2f})cm "
            f"obstacles={len(pkt.obstacles)} fps={pkt.fps:.2f}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive SAR + Obstacles 2D Floor Radar.")
    ap.add_argument("--port", default=None, help="OpenMV serial port (auto-detect if omitted)")
    ap.add_argument("--mock", action="store_true", help="Run offline using mock_openmv simulator")
    ap.add_argument("--headless", action="store_true", help="Run without X11 GUI window (for CI tests)")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Auto-exit after N seconds (0=forever)")
    ap.add_argument("--dump-frame", default=None, help="Save final composite dashboard image on exit")
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS_PATH)
    ap.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSICS_PATH)
    args = ap.parse_args()
    return run_radar(
        port=args.port,
        mock=args.mock,
        headless=args.headless,
        max_seconds=args.max_seconds,
        dump_frame=args.dump_frame,
        intrinsics_path=args.intrinsics,
        extrinsics_path=args.extrinsics,
    )


if __name__ == "__main__":
    raise SystemExit(main())
