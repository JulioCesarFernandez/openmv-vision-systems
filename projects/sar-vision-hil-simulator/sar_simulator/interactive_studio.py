#!/usr/bin/env python3
"""Interactive SAR Control Studio with Live Camera Minimap & Confidence Vector.

Lets the user interactively control the SAR target inside the calibrated ROI:
  - Move target (left-click / drag, or Arrow keys / WASD)
  - Resize target (mouse wheel or +/-) and rotate ([ / ])
  - Adjust illumination/brightness, smoke density, and optical blur
  - Switch terrain scenario (forest, maritime, desert, urban rubble)
  - Place/drag/clear occluding objects (branches, beams, rocks, tarps) and distractors

On the right sidebar (outside the camera ROI), renders a live 240x320 minimap
showing the projected ROI, Ground Truth, the position & bounding box detected
by the OpenMV Cam H7 Plus, a vector arrow to the detected target, and its
confidence score.

Usage
-----
  venv/bin/python sar_simulator/interactive_studio.py          # real OpenMV USB
  venv/bin/python sar_simulator/interactive_studio.py --mock   # virtual camera (no hardware)
"""
from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.fov_config import DEFAULT_FOV_PATH, FovCalibration  # noqa: E402
from evaluation.metrics import TelemetryRecord, compute_iou, project_gt_to_camera  # noqa: E402
from evaluation.mock_openmv import run_mock_script  # noqa: E402
from evaluation.openmv_runner import _calibrated_cam_roi, _warp_screen_to_mock_cam, parse_telemetry_line  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402
from sar_simulator.env_generator import FrameGroundTruth, _fbm_texture  # noqa: E402
from sar_simulator.fiducials import Rect, compute_layout, draw_tags  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "deployed_main.py"
WIN = "SAR-EDGE-FORGE Interactive Studio"

TERRAINS = ("forest", "maritime", "desert", "rubble")
OCCLUDER_KINDS = ("branch", "beam", "rock", "tarp")

KEY_LEFT = {65361, 2424832}
KEY_UP = {65362, 2490368}
KEY_RIGHT = {65363, 2555904}
KEY_DOWN = {65364, 2621440}


@dataclass
class OccluderObj:
    kind: str           # branch, beam, rock, tarp
    x: float            # ROI coords
    y: float
    w: float
    h: float
    angle: float = 0.0
    color: Tuple[int, int, int] = (34, 44, 38)


@dataclass
class DistractorObj:
    x: float
    y: float
    vx: float
    vy: float
    w: int
    h: int
    angle: float
    color: Tuple[int, int, int]


@dataclass
class SharedCamTelemetry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: TelemetryRecord = field(default_factory=TelemetryRecord)
    status: str = "connecting"
    error: str = ""
    last_t: float = 0.0


# =============================================================================
#  Camera workers (Real USB & Live Mock)
# =============================================================================
class RealTelemetryThread(threading.Thread):
    def __init__(self, state: SharedCamTelemetry, script_code: str, port: Optional[str]):
        super().__init__(daemon=True)
        self.state = state
        self.script_code = script_code
        self.port = port
        self._stop = threading.Event()
        self._restart = threading.Event()

    def request_restart(self) -> None:
        self._restart.set()

    def stop(self) -> None:
        self._stop.set()

    def _set_status(self, status: str, error: str = "") -> None:
        with self.state.lock:
            self.state.status = status
            self.state.error = error

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self._set_status("connecting")
                with OpenMVLink(self.port) as cam:
                    self.port = cam.port
                    while not self._stop.is_set():
                        self._restart.clear()
                        self._set_status("starting (exposure 1.5s)")
                        cam.start_script(self.script_code)
                        for ln in cam.lines():
                            if self._stop.is_set() or self._restart.is_set():
                                break
                            if not ln:
                                continue
                            rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                            if rec is not None:
                                with self.state.lock:
                                    self.state.latest = rec
                                    self.state.last_t = rec.t_recv
                                    self.state.status = "live (USB)"
                                    self.state.error = ""
                        cam.stop()
                        if not self._restart.is_set():
                            break
            except OpenMVError as e:
                self._set_status("error", str(e).strip().splitlines()[-1][:120])
                time.sleep(1.0)
            except Exception as e:
                self._set_status("error", f"{type(e).__name__}: {e}"[:120])
                time.sleep(1.0)


class LiveMockThread(threading.Thread):
    """Runs the actual MicroPython candidate script continuously in mock mode."""

    def __init__(self, state: SharedCamTelemetry, script_code: str, calib: FovCalibration):
        super().__init__(daemon=True)
        self.state = state
        self.script_code = script_code
        self.calib = calib
        self.H = calib.H_screen_to_cam()
        self._stop = threading.Event()
        self._frame_q: "queue.Queue[Tuple[np.ndarray, FrameGroundTruth]]" = queue.Queue(maxsize=2)
        self._rng = np.random.default_rng(7)

    def push_frame(self, canvas: np.ndarray, gt: FrameGroundTruth) -> None:
        if self._frame_q.full():
            try:
                self._frame_q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_q.put_nowait((canvas, gt))
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop.set()
        self.push_frame(np.zeros((self.calib.screen_h, self.calib.screen_w, 3), np.uint8),
                        FrameGroundTruth(0, 1, False, 0.0, None, None, None, None, None))

    def request_restart(self) -> None:
        pass

    def run(self) -> None:
        assert self.H is not None
        # Wrap stdout handling by polling run_mock_script in batches of 15 snapshots
        while not self._stop.is_set():
            def next_cam() -> Tuple[np.ndarray, FrameGroundTruth]:
                while not self._stop.is_set():
                    try:
                        scr, gt = self._frame_q.get(timeout=0.1)
                        cam = _warp_screen_to_mock_cam(scr, self.H, self.calib.camera_w, self.calib.camera_h, self._rng)
                        return cam, gt
                    except queue.Empty:
                        continue
                raise KeyboardInterrupt()

            try:
                res = run_mock_script(
                    self.script_code,
                    next_cam_frame=next_cam,
                    max_snapshots=300,
                    rotate_cw_expected=self.calib.rotate_cw,
                )
                for _, ln in res.telemetry_pairs:
                    rec = parse_telemetry_line(ln, t_recv=time.monotonic())
                    if rec is not None:
                        with self.state.lock:
                            self.state.latest = rec
                            self.state.last_t = rec.t_recv
                            self.state.status = "live (MOCK)"
                            self.state.error = res.error
                if res.crashed and not self._stop.is_set():
                    with self.state.lock:
                        self.state.status = "error"
                        self.state.error = res.error
                    time.sleep(0.5)
            except KeyboardInterrupt:
                break


#Wait: running run_mock_script in 300-snapshot batches only emits telemetry after batch finishes!
#For live interactive mock, let's stream every single telemetry line immediately via a custom print hook!
class StreamingMockThread(threading.Thread):
    def __init__(self, state: SharedCamTelemetry, script_code: str, calib: FovCalibration):
        super().__init__(daemon=True)
        self.state = state
        self.script_code = script_code
        self.calib = calib
        self.H = calib.H_screen_to_cam()
        self._stop = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_scene: Optional[Tuple[np.ndarray, FrameGroundTruth]] = None
        self._new_evt = threading.Event()
        self._rng = np.random.default_rng(7)

    def push_frame(self, canvas: np.ndarray, gt: FrameGroundTruth) -> None:
        with self._latest_lock:
            self._latest_scene = (canvas, gt)
        self._new_evt.set()

    def request_restart(self) -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
        self._new_evt.set()

    def run(self) -> None:
        import json as _json
        import math as _math
        import evaluation.mock_openmv as mo

        assert self.H is not None
        while not self._stop.is_set():
            if not self._new_evt.wait(timeout=0.1):
                continue
            break

        def next_cam() -> Tuple[np.ndarray, FrameGroundTruth]:
            while not self._stop.is_set():
                self._new_evt.wait(timeout=0.05)
                self._new_evt.clear()
                with self._latest_lock:
                    pair = self._latest_scene
                if pair is not None:
                    scr, gt = pair
                    cam = _warp_screen_to_mock_cam(scr, self.H, self.calib.camera_w, self.calib.camera_h, self._rng)
                    time.sleep(0.028)  # ~32 FPS pacing
                    return cam, gt
            raise mo._MockStop()

        sensor_mod = mo._MockSensorModule(next_cam, max_snapshots=10_000_000, rotate_cw_expected=self.calib.rotate_cw)

        def _live_print(*args, **kwargs) -> None:
            ln = " ".join(str(a) for a in args)
            rec = parse_telemetry_line(ln, t_recv=time.monotonic())
            if rec is not None:
                with self.state.lock:
                    self.state.latest = rec
                    self.state.last_t = rec.t_recv
                    self.state.status = "live (MOCK)"
                    self.state.error = ""

        ns: Dict[str, object] = {
            "__name__": "__main__",
            "sensor": sensor_mod,
            "image": mo._MockImageModule,
            "time": mo._MockTimeModule(),
            "gc": mo._MockGcModule(),
            "math": _math,
            "ulab": mo._MockUlabModule,
            "json": _json,
            "print": _live_print,
        }
        real_import = __import__

        def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in ("sensor", "image", "time", "gc", "math", "ulab"):
                return ns[name]
            if name.startswith("ulab."):
                return mo._MockUlabModule.numpy
            return real_import(name, globals, locals, fromlist, level)

        ns["__builtins__"] = dict(__builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__)
        ns["__builtins__"]["__import__"] = _mock_import
        ns["__builtins__"]["print"] = _live_print

        try:
            exec(compile(self.script_code, "<deployed_main_mock>", "exec"), ns)
        except mo._MockStop:
            pass
        except Exception as e:
            with self.state.lock:
                self.state.status = "error"
                self.state.error = f"{type(e).__name__}: {e}"


# =============================================================================
#  Interactive Studio
# =============================================================================
class InteractiveStudio:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.calib = FovCalibration.load(Path(args.calib))
        self.sw, self.sh = self.calib.screen_w, self.calib.screen_h
        self.roi = Rect(self.calib.roi_x, self.calib.roi_y, self.calib.roi_w, self.calib.roi_h)
        self.layout = compute_layout(self.roi, self.calib.tag_frac)
        self.H = self.calib.H_screen_to_cam()

        # Pre-render all 4 terrain textures
        self._rng = np.random.default_rng(123)
        self._terrains = {name: self._build_terrain(name) for name in TERRAINS}
        self.terrain_idx = 0

        # Smoke textures
        sh2, sw2 = max(16, self.roi.h // 2), max(16, self.roi.w // 2)
        self._smoke_a = _fbm_texture(sh2, sw2, self._rng, octaves=(48, 24, 12))
        self._smoke_b = _fbm_texture(sh2, sw2, self._rng, octaves=(60, 28, 14))

        # Target state (ROI coords)
        self.target_visible = True
        self.tx = self.roi.w * 0.5
        self.ty = self.roi.h * 0.5
        self.base_w = max(56, int(round(min(self.roi.w, self.roi.h) * 0.14)))
        self.base_h = max(44, int(round(self.base_w * 0.76)))
        self.scale = 1.0
        self.theta = 0.0
        self.auto_drift = False
        self.vx, self.vy = 3.2, 2.4

        # Environment controls
        self.illumination = 1.0    # 0.35 .. 1.45
        self.smoke_alpha = 0.0     # 0.00 .. 0.90
        self.blur_sigma = 0.0      # 0.0 .. 10.0
        self.show_tags = True
        self.show_gt_box = False   # Off inside ROI so camera doesn't see green GT box!
        self.frame_idx = 0

        # Objects on top / distractors
        self.occluders: List[OccluderObj] = []
        self.occluder_kind_idx = 0
        self.distractors: List[DistractorObj] = []

        # Mouse interaction state
        self._drag_mode: Optional[str] = None     # "target" or "occ:<idx>"
        self._drag_off = (0.0, 0.0)
        self._buttons: List[Tuple[Tuple[int, int, int, int], str, callable]] = []

        # Camera telemetry link
        raw_code = Path(args.script).read_text()
        patch_kw: Dict[str, object] = {"ROTATE_90_CW": self.calib.rotate_cw}
        if not args.full_fov and "SEARCH_ROI" in raw_code:
            cam_roi = _calibrated_cam_roi(self.calib)
            if cam_roi is not None:
                patch_kw["SEARCH_ROI"] = cam_roi
        self.cam_code = patch_constants(raw_code, **patch_kw)

        self.cam_state = SharedCamTelemetry()
        if args.mock:
            self.cam = StreamingMockThread(self.cam_state, self.cam_code, self.calib)
        else:
            port = args.port or find_openmv_port()
            if not port:
                raise SystemExit("ERROR: No OpenMV detected on USB. Connect camera or pass --mock.")
            self.cam = RealTelemetryThread(self.cam_state, self.cam_code, port)

    # ---------------------------------------------------------------- terrains
    def _build_terrain(self, kind: str) -> np.ndarray:
        h, w = self.roi.h, self.roi.w
        n1 = _fbm_texture(h, w, self._rng, octaves=(72, 32, 14))
        n2 = _fbm_texture(h, w, self._rng, octaves=(24, 10, 5))
        bg = np.zeros((h, w, 3), np.float32)
        if kind == "maritime":
            bg[..., 0] = 112 + 48 * n1 + 22 * n2
            bg[..., 1] = 80 + 30 * n1 + 14 * n2
            bg[..., 2] = 36 + 18 * n1 + 10 * n2
        elif kind == "desert":
            bg[..., 0] = 58 + 26 * n1 + 12 * n2
            bg[..., 1] = 98 + 32 * n1 + 16 * n2
            bg[..., 2] = 122 + 34 * n1 + 16 * n2
        elif kind == "rubble":
            bg[..., 0] = 68 + 32 * n1 + 24 * n2
            bg[..., 1] = 72 + 32 * n1 + 24 * n2
            bg[..., 2] = 76 + 32 * n1 + 24 * n2
        else:  # forest
            bg[..., 0] = 46 + 26 * n1 + 14 * n2
            bg[..., 1] = 86 + 46 * n1 + 24 * n2
            bg[..., 2] = 44 + 22 * n1 + 12 * n2
        return np.clip(bg, 0, 255).astype(np.uint8)

    @property
    def terrain_name(self) -> str:
        return TERRAINS[self.terrain_idx]

    @property
    def next_occluder_kind(self) -> str:
        return OCCLUDER_KINDS[self.occluder_kind_idx]

    # ---------------------------------------------------------------- objects
    def add_occluder(self, kind: str, rx: Optional[float] = None, ry: Optional[float] = None) -> None:
        cx = self.tx if rx is None else rx
        cy = self.ty if ry is None else ry
        if kind == "branch":
            obj = OccluderObj("branch", cx, cy, self.roi.w * 0.65, 26, angle=float(self._rng.uniform(-25, 25)), color=(28, 42, 32))
        elif kind == "beam":
            obj = OccluderObj("beam", cx, cy, self.roi.w * 0.55, 34, angle=float(self._rng.uniform(-15, 15)), color=(62, 66, 70))
        elif kind == "rock":
            obj = OccluderObj("rock", cx, cy, 78, 56, angle=float(self._rng.uniform(0, 180)), color=(58, 62, 68))
        else:  # tarp
            obj = OccluderObj("tarp", cx, cy, 88, 64, angle=float(self._rng.uniform(-20, 20)), color=(86, 68, 46))
        self.occluders.append(obj)

    def toggle_distractors(self) -> None:
        if len(self.distractors) >= 6:
            self.distractors.clear()
            return
        palette = [(38, 76, 112), (42, 86, 118), (55, 84, 108), (48, 66, 102)]
        for i in range(3):
            self.distractors.append(DistractorObj(
                x=float(self._rng.uniform(80, self.roi.w - 80)),
                y=float(self._rng.uniform(80, self.roi.h - 80)),
                vx=float(self._rng.uniform(-2.2, 2.2)),
                vy=float(self._rng.uniform(-2.2, 2.2)),
                w=int(self._rng.integers(24, 48)),
                h=int(self._rng.integers(20, 40)),
                angle=float(self._rng.uniform(0, 180)),
                color=palette[(len(self.distractors) + i) % len(palette)],
            ))

    # --------------------------------------------------------------- rendering
    def _draw_target(self, roi_img: np.ndarray, mask: np.ndarray) -> None:
        w = self.base_w * self.scale
        h = self.base_h * self.scale
        cos_t, sin_t = math.cos(self.theta), math.sin(self.theta)
        R = np.array([[cos_t, -sin_t], [sin_t, cos_t]], np.float64)

        def xform(pts: np.ndarray) -> np.ndarray:
            return np.round((pts @ R.T) + np.array([self.tx, self.ty])).astype(np.int32)

        hw, hh = w * 0.5, h * 0.5
        hull = np.array([
            [-hw * 0.85, -hh], [hw * 0.85, -hh], [hw, -hh * 0.45], [hw, hh * 0.45],
            [hw * 0.85, hh], [-hw * 0.85, hh], [-hw, hh * 0.45], [-hw, -hh * 0.45],
        ], np.float64)
        pts = xform(hull)
        cv2.fillPoly(roi_img, [pts], (20, 96, 255))
        cv2.fillPoly(mask, [pts], 255)
        cv2.polylines(roi_img, [pts], True, (14, 68, 225), 2, cv2.LINE_AA)
        cv2.fillPoly(roi_img, [xform(hull * 0.58)], (18, 78, 238))

        sw = max(2.0, 4.0 * self.scale)
        for sx in (-hw * 0.62, hw * 0.62):
            stripe = np.array([[sx - sw, -hh * 0.52], [sx + sw, -hh * 0.52],
                               [sx + sw, hh * 0.52], [sx - sw, hh * 0.52]], np.float64)
            cv2.fillPoly(roi_img, [xform(stripe)], (230, 240, 245))

    def _draw_occluder(self, roi_img: np.ndarray, occl_mask: np.ndarray, o: OccluderObj) -> None:
        if o.kind in ("branch", "beam", "tarp"):
            rad = math.radians(o.angle)
            c, s = math.cos(rad), math.sin(rad)
            hw, hh = o.w * 0.5, o.h * 0.5
            pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], np.float64)
            R = np.array([[c, -s], [s, c]], np.float64)
            poly = np.round((pts @ R.T) + np.array([o.x, o.y])).astype(np.int32)
            cv2.fillPoly(roi_img, [poly], o.color)
            cv2.fillPoly(occl_mask, [poly], 255)
            if o.kind == "beam":
                cv2.polylines(roi_img, [poly], True, (90, 96, 102), 2, cv2.LINE_AA)
        else:  # rock
            center = (int(round(o.x)), int(round(o.y)))
            axes = (int(round(o.w * 0.5)), int(round(o.h * 0.5)))
            cv2.ellipse(roi_img, center, axes, o.angle, 0, 360, o.color, -1, cv2.LINE_AA)
            cv2.ellipse(occl_mask, center, axes, o.angle, 0, 360, 255, -1)

    def render_scene_and_gt(self) -> Tuple[np.ndarray, FrameGroundTruth]:
        if self.auto_drift:
            self.tx += self.vx
            self.ty += self.vy
            if self.tx < 45 or self.tx > self.roi.w - 45:
                self.vx = -self.vx
                self.tx = float(np.clip(self.tx, 45, self.roi.w - 45))
            if self.ty < 45 or self.ty > self.roi.h - 45:
                self.vy = -self.vy
                self.ty = float(np.clip(self.ty, 45, self.roi.h - 45))

        for d in self.distractors:
            d.x += d.vx
            d.y += d.vy
            if d.x < 25 or d.x > self.roi.w - 25:
                d.vx = -d.vx
            if d.y < 25 or d.y > self.roi.h - 25:
                d.vy = -d.vy

        roi_img = self._terrains[self.terrain_name].copy()
        target_mask = np.zeros((self.roi.h, self.roi.w), np.uint8)
        occl_mask = np.zeros((self.roi.h, self.roi.w), np.uint8)

        for d in self.distractors:
            cv2.ellipse(roi_img, (int(d.x), int(d.y)), (d.w // 2, d.h // 2), d.angle, 0, 360, d.color, -1, cv2.LINE_AA)

        if self.target_visible:
            self._draw_target(roi_img, target_mask)

        for o in self.occluders:
            self._draw_occluder(roi_img, occl_mask, o)

        # Illumination scaling
        if abs(self.illumination - 1.0) > 1e-2:
            roi_img = cv2.convertScaleAbs(roi_img, alpha=self.illumination, beta=(self.illumination - 1.0) * 18.0)

        # Dynamic smoke layer
        if self.smoke_alpha > 1e-2:
            sh2, sw2 = self._smoke_a.shape
            t1 = np.roll(self._smoke_a, shift=(self.frame_idx % sh2, (self.frame_idx * 2) % sw2), axis=(0, 1))
            t2 = np.roll(self._smoke_b, shift=(self.frame_idx % sh2, (-self.frame_idx) % sw2), axis=(0, 1))
            dens = 0.55 * t1 + 0.45 * t2
            alpha_h = np.clip(self.smoke_alpha * (0.25 + 0.75 * dens), 0.0, 0.96)
            alpha = cv2.resize(alpha_h, (self.roi.w, self.roi.h), interpolation=cv2.INTER_LINEAR)[..., None]
            roi_img = (roi_img * (1.0 - alpha) + alpha * np.float32(168.0)).astype(np.uint8)

        # Optical blur
        if self.blur_sigma > 0.4:
            k = max(3, int(round(self.blur_sigma * 3)) | 1)
            roi_img = cv2.GaussianBlur(roi_img, (k, k), self.blur_sigma)

        # Compute GT
        present = False
        vis_frac = 0.0
        bbox_roi = bbox_screen = None
        c_roi = c_screen = None
        poly_screen = None
        if self.target_visible and self.smoke_alpha < 0.88:
            tot = int(np.count_nonzero(target_mask))
            vis_mask = cv2.bitwise_and(target_mask, cv2.bitwise_not(occl_mask))
            vis_px = int(np.count_nonzero(vis_mask))
            if tot > 0 and vis_px > 0:
                vis_frac = vis_px / float(tot)
                if vis_frac >= 0.20:
                    present = True
                    ys, xs = np.where(target_mask > 0 if vis_frac >= 0.45 else vis_mask > 0)
                    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                    bbox_roi = (x0, y0, x1 - x0, y1 - y0)
                    bbox_screen = (self.roi.x + x0, self.roi.y + y0, x1 - x0, y1 - y0)
                    c_roi = (round(float(xs.mean()), 2), round(float(ys.mean()), 2))
                    c_screen = (round(self.roi.x + c_roi[0], 2), round(self.roi.y + c_roi[1], 2))
                    poly_screen = [
                        [float(self.roi.x + x0), float(self.roi.y + y0)],
                        [float(self.roi.x + x1), float(self.roi.y + y0)],
                        [float(self.roi.x + x1), float(self.roi.y + y1)],
                        [float(self.roi.x + x0), float(self.roi.y + y1)],
                    ]

        canvas = np.full((self.sh, self.sw, 3), 24, np.uint8)
        canvas[self.roi.y:self.roi.y + self.roi.h, self.roi.x:self.roi.x + self.roi.w] = roi_img
        if self.show_tags:
            draw_tags(canvas, self.layout, quiet_val=175)
        cv2.rectangle(canvas, (self.roi.x, self.roi.y),
                      (self.roi.x + self.roi.w - 1, self.roi.y + self.roi.h - 1), (130, 130, 130), 1)

        gt = FrameGroundTruth(
            frame_idx=self.frame_idx,
            level=0,
            target_present=present,
            visible_fraction=round(vis_frac, 3),
            bbox_screen=bbox_screen,
            bbox_roi=bbox_roi,
            centroid_screen=c_screen,
            centroid_roi=c_roi,
            polygon_screen=poly_screen,
            smoke_opacity=round(self.smoke_alpha, 2),
            blur_sigma=round(self.blur_sigma, 2),
            occlusion_frac=round(1.0 - vis_frac, 3),
            num_distractors=len(self.distractors),
        )
        self.frame_idx += 1
        return canvas, gt

    # ------------------------------------------------------- right-side minimap
    def render_sidebars(self, canvas: np.ndarray, gt: FrameGroundTruth) -> None:
        """Draw the camera minimap, detection vector, confidence meter & controls outside ROI."""
        with self.cam_state.lock:
            rec = self.cam_state.latest
            status = self.cam_state.status
            err_msg = self.cam_state.error

        # ---------- Left sidebar: compact status & scene readouts ----------
        lx, ly = 10, 18
        left_w = max(0, self.roi.x - 16)
        if left_w >= 180:
            cv2.putText(canvas, "SAR STUDIO", (lx, ly + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
            info_rows = [
                (f"Terrain:  {self.terrain_name.upper()}", (220, 220, 220)),
                (f"Target:   {'VISIBLE' if self.target_visible else 'HIDDEN'}", (0, 230, 0) if self.target_visible else (0, 120, 255)),
                (f"Size:     {self.scale:.2f}x  Rot: {math.degrees(self.theta):+.0f}deg", (200, 200, 200)),
                (f"Light:    {self.illumination:.2f}x", (200, 220, 255)),
                (f"Smoke:    {int(self.smoke_alpha * 100)}%", (210, 210, 210)),
                (f"Blur:     {self.blur_sigma:.1f} px", (210, 210, 210)),
                (f"Occluders:{len(self.occluders)} ({self.next_occluder_kind})", (210, 210, 210)),
                (f"Distract: {len(self.distractors)}", (210, 210, 210)),
                (f"Drift:    {'AUTO' if self.auto_drift else 'MANUAL'}", (0, 220, 255) if self.auto_drift else (180, 180, 180)),
                ("", (0, 0, 0)),
                ("MOUSE (inside ROI):", (0, 210, 240)),
                (" L-drag  move target / obj", (175, 175, 175)),
                (" R-click drop occluder", (175, 175, 175)),
                (" Wheel   target size", (175, 175, 175)),
                ("", (0, 0, 0)),
                ("KEYS:", (0, 210, 240)),
                (" Arrows  move target", (175, 175, 175)),
                (" +/-  size   [ / ]  rotate", (175, 175, 175)),
                (" B/N  light  H/J    smoke", (175, 175, 175)),
                (" K/L  blur   T      terrain", (175, 175, 175)),
                (" O    add occluder", (175, 175, 175)),
                (" P    cycle occ kind", (175, 175, 175)),
                (" X    clear occluders", (175, 175, 175)),
                (" D    +3 distractors", (175, 175, 175)),
                (" SPACE hide/show target", (175, 175, 175)),
                (" M    auto drift", (175, 175, 175)),
                (" A    toggle AprilTags", (175, 175, 175)),
                (" G    re-lock exposure", (175, 175, 175)),
                (" Q    quit", (175, 175, 175)),
            ]
            for i, (txt, col) in enumerate(info_rows):
                if txt:
                    cv2.putText(canvas, txt, (lx, ly + 42 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

        # ---------- Right sidebar: Camera Minimap + Vector + Confidence ----------
        rx0 = self.roi.x + self.roi.w + 14
        rw_avail = self.sw - rx0 - 10
        if rw_avail < 180:
            return

        # Header
        cv2.putText(canvas, "CAMERA MINIMAP (240x320)", (rx0, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 220, 255), 1, cv2.LINE_AA)
        st_col = (0, 220, 0) if status.startswith("live") else ((0, 200, 255) if "start" in status or "conn" in status else (0, 60, 255))
        cv2.putText(canvas, f"Link: {status} | {rec.fps:.1f} FPS", (rx0, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, st_col, 1, cv2.LINE_AA)

        # Minimap panel
        cam_w, cam_h = self.calib.camera_w, self.calib.camera_h
        scale = min((rw_avail - 8) / cam_w, 360 / cam_h)
        mw, mh = int(round(cam_w * scale)), int(round(cam_h * scale))
        mx0, my0 = rx0 + (rw_avail - mw) // 2, 58

        mmap = np.full((mh, mw, 3), 18, np.uint8)
        # Subtle radar grid
        for gx in range(0, cam_w, 40):
            px = int(round(gx * scale))
            cv2.line(mmap, (px, 0), (px, mh), (35, 35, 40), 1)
        for gy in range(0, cam_h, 40):
            py = int(round(gy * scale))
            cv2.line(mmap, (0, py), (mw, py), (35, 35, 40), 1)

        # Draw projected calibrated screen ROI quad in minimap
        roi_origin = (mw // 2, mh // 2)
        if self.H is not None:
            r_quad = cv2.perspectiveTransform(self.roi.corners().reshape(-1, 1, 2), self.H).reshape(-1, 2)
            r_pts = np.round(r_quad * scale).astype(np.int32)
            cv2.polylines(mmap, [r_pts], True, (110, 110, 40), 1, cv2.LINE_AA)
            roi_c = r_quad.mean(axis=0)
            roi_origin = (int(round(roi_c[0] * scale)), int(round(roi_c[1] * scale)))
            cv2.drawMarker(mmap, roi_origin, (90, 90, 90), cv2.MARKER_CROSS, 12, 1)

            # Projected Ground Truth box (reference)
            gt_proj = project_gt_to_camera(gt, self.H, cam_w, cam_h)
            if gt_proj is not None:
                gb, gc_pt = gt_proj
                gx0, gy0 = int(round(gb[0] * scale)), int(round(gb[1] * scale))
                gx1, gy1 = int(round((gb[0] + gb[2]) * scale)), int(round((gb[1] + gb[3]) * scale))
                cv2.rectangle(mmap, (gx0, gy0), (gx1, gy1), (200, 170, 50), 1)
                cv2.circle(mmap, (int(round(gc_pt[0] * scale)), int(round(gc_pt[1] * scale))), 3, (200, 170, 50), -1)
        else:
            gt_proj = None

        # Detected bounding box & POSITION VECTOR from camera
        if rec.detected and len(rec.bbox) == 4:
            bx, by, bw, bh = rec.bbox
            p0 = (int(round(bx * scale)), int(round(by * scale)))
            p1 = (int(round((bx + bw) * scale)), int(round((by + bh) * scale)))
            dc = (int(round(rec.cx * scale)), int(round(rec.cy * scale)))

            # Color shifts with confidence (yellow-orange -> bright green)
            conf_clamped = max(0.0, min(1.0, rec.conf))
            vec_col = (0, int(130 + 125 * conf_clamped), int(255 * (1.0 - conf_clamped * 0.8)))

            cv2.rectangle(mmap, p0, p1, vec_col, 2)
            dist_px = math.hypot(dc[0] - roi_origin[0], dc[1] - roi_origin[1])
            tip_frac = min(0.35, 10.0 / max(10.0, dist_px))
            cv2.arrowedLine(mmap, roi_origin, dc, vec_col, 2, cv2.LINE_AA, tipLength=tip_frac)
            cv2.drawMarker(mmap, dc, (0, 255, 0), cv2.MARKER_CROSS, 10, 2)

            # Vector coordinates label near tip
            dx_cam = rec.cx - (roi_origin[0] / scale)
            dy_cam = rec.cy - (roi_origin[1] / scale)
            lbl = f"({rec.cx},{rec.cy}) d=({dx_cam:+.0f},{dy_cam:+.0f})"
            tx_lbl = max(4, min(mw - 145, dc[0] - 40))
            ty_lbl = max(14, dc[1] - 12 if dc[1] > 28 else dc[1] + 20)
            cv2.putText(mmap, lbl, (tx_lbl, ty_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(mmap, "SCANNING - NO LOCK", (mw // 2 - 74, mh // 2 - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 80, 255), 1, cv2.LINE_AA)

        canvas[my0:my0 + mh, mx0:mx0 + mw] = mmap
        cv2.rectangle(canvas, (mx0 - 1, my0 - 1), (mx0 + mw, my0 + mh), (90, 120, 140), 1)

        # ---------- Confidence meter & live metrics ----------
        cy_bar = my0 + mh + 18
        conf = max(0.0, min(1.0, rec.conf)) if rec.detected else 0.0
        cv2.putText(canvas, f"CONFIDENCE: {conf*100:5.1f}%", (rx0, cy_bar),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)

        bar_y0, bar_y1 = cy_bar + 10, cy_bar + 30
        bar_w = rw_avail - 8
        cv2.rectangle(canvas, (rx0, bar_y0), (rx0 + bar_w, bar_y1), (45, 45, 50), -1)
        fill_w = int(round(bar_w * conf))
        if fill_w > 0:
            bar_col = (0, int(100 + 155 * conf), int(255 * (1.0 - conf)))
            cv2.rectangle(canvas, (rx0, bar_y0), (rx0 + fill_w, bar_y1), bar_col, -1)
        cv2.rectangle(canvas, (rx0, bar_y0), (rx0 + bar_w, bar_y1), (130, 130, 140), 1)

        my_txt = bar_y1 + 24
        if rec.detected:
            det_txt = f"POS: cx={rec.cx:3d} cy={rec.cy:3d}  bbox={rec.bbox}"
            det_col = (0, 235, 100)
        else:
            det_txt = "POS: not detected"
            det_col = (80, 100, 240)
        cv2.putText(canvas, det_txt[:44], (rx0, my_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.42, det_col, 1, cv2.LINE_AA)

        if gt_proj is not None and rec.detected and len(rec.bbox) == 4:
            gb, gc_pt = gt_proj
            iou = compute_iou(tuple(rec.bbox), gb)
            err_px = math.hypot(rec.cx - gc_pt[0], rec.cy - gc_pt[1])
            cv2.putText(canvas, f"LIVE IoU: {iou:.3f} | Err: {err_px:.1f} px",
                        (rx0, my_txt + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 220, 120), 1, cv2.LINE_AA)
        elif gt_proj is None and rec.detected:
            cv2.putText(canvas, "FALSE POSITIVE (target absent/hidden)",
                        (rx0, my_txt + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (40, 60, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, f"GT vis: {gt.visible_fraction*100:.0f}%",
                        (rx0, my_txt + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1, cv2.LINE_AA)

        if err_msg:
            cv2.putText(canvas, f"ERR: {err_msg[:38]}", (rx0, my_txt + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 60, 255), 1, cv2.LINE_AA)

        # ---------- Clickable buttons at bottom-right ----------
        self._buttons.clear()
        btn_specs = [
            ("Terrain (T)", lambda: setattr(self, "terrain_idx", (self.terrain_idx + 1) % len(TERRAINS))),
            ("Add Obj (O)", lambda: self.add_occluder(self.next_occluder_kind)),
            ("Clear Obj (X)", lambda: self.occluders.clear()),
            ("Distract (D)", self.toggle_distractors),
            ("Hide/Show", lambda: setattr(self, "target_visible", not self.target_visible)),
            ("Drift (M)", lambda: setattr(self, "auto_drift", not self.auto_drift)),
            ("Smoke +", lambda: setattr(self, "smoke_alpha", min(0.90, self.smoke_alpha + 0.15))),
            ("Smoke -", lambda: setattr(self, "smoke_alpha", max(0.0, self.smoke_alpha - 0.15))),
            ("Light +", lambda: setattr(self, "illumination", min(1.45, self.illumination + 0.15))),
            ("Light -", lambda: setattr(self, "illumination", max(0.35, self.illumination - 0.15))),
        ]
        by0 = my_txt + 58
        cols = 2
        bw_btn = (rw_avail - 16) // cols
        bh_btn = 28
        for idx, (label, fn) in enumerate(btn_specs):
            r_idx, c_idx = divmod(idx, cols)
            bx0 = rx0 + c_idx * (bw_btn + 6)
            by = by0 + r_idx * (bh_btn + 6)
            if by + bh_btn > self.sh - 6:
                break
            cv2.rectangle(canvas, (bx0, by), (bx0 + bw_btn, by + bh_btn), (52, 62, 74), -1)
            cv2.rectangle(canvas, (bx0, by), (bx0 + bw_btn, by + bh_btn), (110, 130, 150), 1)
            cv2.putText(canvas, label, (bx0 + 8, by + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            self._buttons.append(((bx0, by, bx0 + bw_btn, by + bh_btn), label, fn))

    # -------------------------------------------------------- input handling
    def on_mouse(self, event: int, x: int, y: int, flags: int, _param) -> None:
        in_roi = (self.roi.x <= x < self.roi.x + self.roi.w and self.roi.y <= y < self.roi.y + self.roi.h)
        rx, ry = x - self.roi.x, y - self.roi.y

        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx0, by0, bx1, by1), _, fn in self._buttons:
                if bx0 <= x <= bx1 and by0 <= y <= by1:
                    fn()
                    return
            if in_roi:
                # Drag an occluder if clicked directly on one near its center; else drag target
                for idx in range(len(self.occluders) - 1, -1, -1):
                    o = self.occluders[idx]
                    if abs(rx - o.x) < max(24, o.w * 0.35) and abs(ry - o.y) < max(24, o.h * 0.45):
                        self._drag_mode = f"occ:{idx}"
                        self._drag_off = (o.x - rx, o.y - ry)
                        return
                self._drag_mode = "target"
                self.tx = float(np.clip(rx, 25, self.roi.w - 25))
                self.ty = float(np.clip(ry, 25, self.roi.h - 25))
                self._drag_off = (0.0, 0.0)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag_mode is not None:
            if self._drag_mode == "target":
                self.tx = float(np.clip(rx, 25, self.roi.w - 25))
                self.ty = float(np.clip(ry, 25, self.roi.h - 25))
            elif self._drag_mode.startswith("occ:"):
                idx = int(self._drag_mode.split(":")[1])
                if 0 <= idx < len(self.occluders):
                    self.occluders[idx].x = float(np.clip(rx + self._drag_off[0], 0, self.roi.w))
                    self.occluders[idx].y = float(np.clip(ry + self._drag_off[1], 0, self.roi.h))
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag_mode = None
        elif event == cv2.EVENT_RBUTTONDOWN and in_roi:
            self.add_occluder(self.next_occluder_kind, rx=float(rx), ry=float(ry))
        elif event == cv2.EVENT_MOUSEWHEEL:
            # OpenCV Qt returns positive/negative delta in upper 16 bits of flags
            delta = flags >> 16
            if delta > 0:
                self.scale = min(2.4, self.scale * 1.08)
            elif delta < 0:
                self.scale = max(0.35, self.scale / 1.08)

    def handle_key(self, k: int) -> bool:
        if k < 0:
            return True
        ch = k & 0xFFFF
        step = 14.0
        if k in KEY_LEFT or ch == 0xFF51:
            self.tx = max(25.0, self.tx - step)
        elif k in KEY_RIGHT or ch == 0xFF53:
            self.tx = min(self.roi.w - 25.0, self.tx + step)
        elif k in KEY_UP or ch == 0xFF52:
            self.ty = max(25.0, self.ty - step)
        elif k in KEY_DOWN or ch == 0xFF54:
            self.ty = min(self.roi.h - 25.0, self.ty + step)
        elif ch in (ord("+"), ord("="), 0xFFAB):
            self.scale = min(2.4, self.scale * 1.08)
        elif ch in (ord("-"), ord("_"), 0xFFAD):
            self.scale = max(0.35, self.scale / 1.08)
        elif ch == ord("["):
            self.theta -= 0.12
        elif ch == ord("]"):
            self.theta += 0.12
        elif ch in (ord("b"), ord("B")):
            self.illumination = min(1.45, self.illumination + 0.08)
        elif ch in (ord("n"), ord("N")):
            self.illumination = max(0.35, self.illumination - 0.08)
        elif ch in (ord("h"), ord("H")):
            self.smoke_alpha = min(0.90, self.smoke_alpha + 0.08)
        elif ch in (ord("j"), ord("J")):
            self.smoke_alpha = max(0.0, self.smoke_alpha - 0.08)
        elif ch in (ord("k"), ord("K")):
            self.blur_sigma = min(10.0, self.blur_sigma + 0.8)
        elif ch in (ord("l"), ord("L")):
            self.blur_sigma = max(0.0, self.blur_sigma - 0.8)
        elif ch in (ord("t"), ord("T")):
            self.terrain_idx = (self.terrain_idx + 1) % len(TERRAINS)
        elif ch in (ord("o"), ord("O")):
            self.add_occluder(self.next_occluder_kind)
        elif ch in (ord("p"), ord("P")):
            self.occluder_kind_idx = (self.occluder_kind_idx + 1) % len(OCCLUDER_KINDS)
        elif ch in (ord("x"), ord("X")):
            self.occluders.clear()
        elif ch in (ord("d"), ord("D")):
            self.toggle_distractors()
        elif ch in (ord("m"), ord("M")):
            self.auto_drift = not self.auto_drift
        elif ch in (ord("a"), ord("A")):
            self.show_tags = not self.show_tags
        elif ch in (ord("g"), ord("G")):
            self.cam.request_restart()
        elif ch == ord(" "):
            self.target_visible = not self.target_visible
        elif ch in (ord("q"), ord("Q"), 27):
            return False
        return True

    # ------------------------------------------------------------------ loop
    def run(self) -> int:
        headless = self.args.headless
        if not headless:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.setMouseCallback(WIN, self.on_mouse)

        canvas, gt = self.render_scene_and_gt()
        if not headless:
            self.render_sidebars(canvas, gt)
            cv2.imshow(WIN, canvas)
            cv2.waitKey(250)  # show scene before camera auto-exposure lock

        self.cam.start()
        t_end = time.monotonic() + self.args.max_seconds if self.args.max_seconds else None
        try:
            while True:
                t0 = time.monotonic()
                canvas, gt = self.render_scene_and_gt()
                if isinstance(self.cam, StreamingMockThread):
                    self.cam.push_frame(canvas, gt)
                self.render_sidebars(canvas, gt)

                if self.args.dump_frame and self.frame_idx == 135:
                    cv2.imwrite(self.args.dump_frame, canvas)

                if t_end and time.monotonic() > t_end:
                    break
                if headless:
                    time.sleep(0.03)
                    continue

                cv2.imshow(WIN, canvas)
                wait_ms = max(1, int((0.033 - (time.monotonic() - t0)) * 1000))
                k = cv2.waitKeyEx(wait_ms)
                if not self.handle_key(k):
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self.cam.stop()
            self.cam.join(timeout=3.0)
            if not headless:
                cv2.destroyAllWindows()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(DEFAULT_FOV_PATH))
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT), help="OpenMV firmware script to execute")
    ap.add_argument("--mock", action="store_true", help="run offline virtual OpenMV camera")
    ap.add_argument("--port", default=None, help="OpenMV USB serial port")
    ap.add_argument("--full-fov", action="store_true", help="do not clamp SEARCH_ROI to calibrated screen")
    ap.add_argument("--headless", action="store_true", help="run without GUI window (only with --mock)")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="auto-exit after N seconds (0 = interactive)")
    ap.add_argument("--dump-frame", default=None, help="save frame 15 screenshot for inspection")
    args = ap.parse_args()
    if args.headless and not args.mock:
        ap.error("--headless requires --mock")
    return InteractiveStudio(args).run()


if __name__ == "__main__":
    sys.exit(main())
