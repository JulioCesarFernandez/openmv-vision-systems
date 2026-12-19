#!/usr/bin/env python3
"""Step 0: camera check and interactive FOV calibrator (OpenMV Cam H7 Plus, 90° mount).

Shows the 4 AprilTag markers (36h11, IDs 0..3) on the monitor at the corners of
an *active area* (ROI) that can be moved and scaled. The camera runs
``openmv_firmware/fov_calib_script.py`` and reports which markers it sees
(``CALIB:`` lines). Markers inside the camera FOV are drawn in green, missing
ones in red (yellow = waiting for confirmation after a change).

Keys
----
  Arrows        move the ROI centre (step: TAB cycles 2/10/40 px)
  + / -         scale ROI width and height
  1 / 2         decrease / increase width only      3 / 4  height only
  5 / 6         shrink / grow the markers
  A             auto-fit: largest ROI that fits in the FOV (needs a homography)
  R             toggle the camera rotation (90° CW <-> 90° CCW) and restart the script
  G             restart the camera script (re-runs auto-exposure/gain)
  C             centre the ROI on the screen         P  show/hide camera preview
  F             toggle fullscreen                    S  save config/fov_calibration.json
  Q / ESC       quit

Usage
-----
  venv/bin/python evaluation/camera_fov_calibrator.py            # real camera, interactive
  venv/bin/python evaluation/camera_fov_calibrator.py --auto     # auto-fit + save + exit
  venv/bin/python evaluation/camera_fov_calibrator.py --mock     # virtual camera (no hardware)
  venv/bin/python evaluation/camera_fov_calibrator.py --mock --headless --auto   # offline test
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.fov_config import DEFAULT_FOV_PATH, FovCalibration, SensorOrientation  # noqa: E402
from evaluation.openmv_serial import OpenMVError, OpenMVLink, find_openmv_port, patch_constants  # noqa: E402
from sar_simulator.fiducials import TAG_IDS, Rect, TagLayout, compute_layout, detect_tags_cv, draw_tags  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIB_SCRIPT = PROJECT_ROOT / "openmv_firmware" / "fov_calib_script.py"
CAM_W, CAM_H = 240, 320
WIN = "SAR-EDGE-FORGE FOV Calibrator"

GREEN, RED, YELLOW, CYAN, WHITE = (0, 200, 0), (0, 0, 230), (0, 210, 230), (230, 200, 0), (255, 255, 255)

KEY_LEFT = {65361, 2424832}
KEY_UP = {65362, 2490368}
KEY_RIGHT = {65363, 2555904}
KEY_DOWN = {65364, 2621440}


# =============================================================================
#  Shared camera state
# =============================================================================
@dataclass
class Detection:
    t: float
    centers: Dict[int, Tuple[float, float]]
    corners: Dict[int, np.ndarray]
    fps: float


@dataclass
class CamState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    history: Deque[Detection] = field(default_factory=lambda: deque(maxlen=120))
    preview: Optional[np.ndarray] = None
    fps: float = 0.0
    info: dict = field(default_factory=dict)
    status: str = "starting"
    error: str = ""
    started_t: float = 0.0     # when the current script started producing data


def parse_calib(payload: dict, t: float) -> Detection:
    centers = {int(k): (float(v[0]), float(v[1])) for k, v in payload.get("tags", {}).items() if int(k) in TAG_IDS}
    corners = {int(k): np.array(v, np.float64).reshape(4, 2)
               for k, v in payload.get("corners", {}).items() if int(k) in TAG_IDS}
    return Detection(t, centers, corners, float(payload.get("fps", 0.0)))


# =============================================================================
#  Camera workers
# =============================================================================
class RealCamera(threading.Thread):
    """Runs fov_calib_script.py on the OpenMV over the raw REPL and parses CALIB/FRAME/INFO."""

    def __init__(self, state: CamState, port: Optional[str], rotate_cw: bool, preview_every: int = 3):
        super().__init__(daemon=True)
        self.state, self.port, self.rotate_cw, self.preview_every = state, port, rotate_cw, preview_every
        self._stop = threading.Event()
        self._restart = threading.Event()

    def request_restart(self, rotate_cw: bool) -> None:
        self.rotate_cw = rotate_cw
        self._restart.set()

    def stop(self) -> None:
        self._stop.set()

    def _set(self, **kw) -> None:
        with self.state.lock:
            for k, v in kw.items():
                setattr(self.state, k, v)

    def run(self) -> None:
        code_base = CALIB_SCRIPT.read_text()
        while not self._stop.is_set():
            try:
                self._set(status="connecting", error="")
                with OpenMVLink(self.port) as cam:
                    self.port = cam.port
                    while not self._stop.is_set():
                        self._restart.clear()
                        code = patch_constants(code_base, ROTATE_90_CW=self.rotate_cw,
                                               PREVIEW_EVERY=self.preview_every)
                        self._set(status="starting script (exposure 1.5 s)", started_t=0.0)
                        with self.state.lock:
                            self.state.history.clear()
                        cam.start_script(code)
                        for ln in cam.lines():
                            if self._stop.is_set() or self._restart.is_set():
                                break
                            if ln:
                                self._handle(ln)
                        cam.stop()
                        if not self._restart.is_set():
                            break  # the script ended on its own: relaunch from the outer loop
            except OpenMVError as e:
                self._set(status="error", error=str(e).strip().splitlines()[-1][:160])
                time.sleep(1.5)
            except Exception as e:  # pyserial / USB unplugged
                self._set(status="error", error=f"{type(e).__name__}: {e}"[:160])
                time.sleep(1.5)

    def _handle(self, ln: str) -> None:
        now = time.monotonic()
        try:
            if ln.startswith("CALIB:"):
                det = parse_calib(json.loads(ln[6:]), now)
                with self.state.lock:
                    self.state.history.append(det)
                    self.state.fps = det.fps
                    if not self.state.started_t:
                        self.state.started_t = now
                    self.state.status = "streaming"
            elif ln.startswith("FRAME:"):
                buf = np.frombuffer(base64.b64decode(ln[6:]), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    with self.state.lock:
                        self.state.preview = img
            elif ln.startswith("INFO:"):
                with self.state.lock:
                    self.state.info = json.loads(ln[5:])
            elif ln.startswith("PREVIEW_ERR:"):
                self._set(error=ln)
        except (ValueError, KeyError, IndexError):
            pass  # partially received line


class MockCamera(threading.Thread):
    """Virtual camera: projects the rendered canvas with a known homography and
    detects the markers with OpenCV. Lets the whole tool be validated without hardware."""

    TRUE_ROTATE_CW = True

    def __init__(self, state: CamState, get_canvas: Callable[[], Optional[np.ndarray]], screen: Tuple[int, int],
                 rotate_cw: bool, fps: float = 18.0, synchronous: bool = False):
        super().__init__(daemon=True)
        self.state, self.get_canvas, self.rotate_cw, self.period = state, get_canvas, rotate_cw, 1.0 / fps
        self.synchronous = synchronous
        SW, SH = screen
        # Physical setup: monitor seen in landscape, side edges outside the FOV
        src = np.float32([[0, 0], [SW, 0], [SW, SH], [0, SH]])
        dst = np.float32([[-70, 92], [306, 84], [298, 296], [-62, 304]])
        self.H_true = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        self._stop = threading.Event()
        self._t_start = time.monotonic()
        self.rng = np.random.default_rng(0)
        state.info = {"fw": "mock", "board": "virtual", "width": CAM_W, "height": CAM_H}

    def request_restart(self, rotate_cw: bool) -> None:
        self.rotate_cw = rotate_cw
        self._t_start = time.monotonic()
        with self.state.lock:
            self.state.history.clear()
            self.state.started_t = 0.0

    def stop(self) -> None:
        self._stop.set()

    def capture(self, canvas: np.ndarray) -> Tuple[np.ndarray, Detection]:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) if canvas.ndim == 3 else canvas
        s = 0.35  # downscale first (anti-aliasing), then perspective warp
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        Hs = self.H_true @ np.diag([1 / s, 1 / s, 1.0])
        cam = cv2.warpPerspective(small, Hs, (CAM_W, CAM_H), flags=cv2.INTER_LINEAR, borderValue=10)
        cam = cv2.GaussianBlur(cam, (3, 3), 0.7)
        cam = np.clip(cam.astype(np.float32) * 0.85 + self.rng.normal(0, 3.0, cam.shape), 0, 255).astype(np.uint8)
        if self.rotate_cw != self.TRUE_ROTATE_CW:
            cam = cv2.rotate(cam, cv2.ROTATE_180)
        tags = detect_tags_cv(cam)
        det = Detection(time.monotonic(), {k: tuple(v["center"]) for k, v in tags.items()},
                        {k: np.array(v["corners"]) for k, v in tags.items()}, 1.0 / self.period)
        prev = cam.copy()
        for k, v in tags.items():
            cv2.polylines(prev, [np.int32(v["corners"])], True, 255, 2)
            cv2.putText(prev, str(k), tuple(np.int32(v["center"])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
        return prev, det

    def step(self) -> None:
        canvas = self.get_canvas()
        if canvas is None:
            return
        if time.monotonic() - self._t_start < 0.8:  # emulate skip_frames
            with self.state.lock:
                self.state.status = "starting script (mock)"
            return
        prev, det = self.capture(canvas)
        with self.state.lock:
            self.state.history.append(det)
            self.state.preview = prev
            self.state.fps = det.fps
            self.state.status = "streaming (mock)"
            if not self.state.started_t:
                self.state.started_t = det.t

    def run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.step()
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))


# =============================================================================
#  Geometry: homography, orientation and auto-fit
# =============================================================================
@dataclass
class HEstimate:
    H: np.ndarray            # screen -> camera
    n_tags: int
    n_points: int
    rms: float
    cam_centers: Dict[int, Tuple[float, float]]
    t: float


def similarity_predictor(src: np.ndarray, dst: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Fit dst ~ s*R*(src) + t (optionally with a reflection) and return the predictor."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    S, D = src - ms, dst - md
    best = None
    for refl in ((False, True) if len(src) >= 3 else (False,)):
        Sx = S * np.array([1.0, -1.0]) if refl else S
        a = float(np.sum(Sx[:, 0] * D[:, 0] + Sx[:, 1] * D[:, 1]))
        b = float(np.sum(Sx[:, 0] * D[:, 1] - Sx[:, 1] * D[:, 0]))
        th = np.arctan2(b, a)
        s = np.hypot(a, b) / max(1e-9, float(np.sum(Sx ** 2)))
        R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        res = float(np.sum((Sx @ R.T - D) ** 2))
        if best is None or res < best[0]:
            best = (res, refl, R)
    _, refl, R = best

    def predict(pts: np.ndarray) -> np.ndarray:
        P = np.asarray(pts, np.float64) - ms
        if refl:
            P = P * np.array([1.0, -1.0])
        return P @ R.T + md
    return predict


def estimate_homography(layout: TagLayout, dets: List[Detection]) -> Optional[HEstimate]:
    """Estimate screen->camera H from recent detections (centers + matched corners)."""
    if not dets:
        return None
    seen: Dict[int, List[Tuple[float, float]]] = {}
    for d in dets:
        for k, c in d.centers.items():
            seen.setdefault(k, []).append(c)
    ids = sorted(seen)
    med = {k: tuple(np.median(np.array(seen[k]), axis=0)) for k in ids}

    src, dst = [], []
    for k in ids:
        src.append(layout.centers[k]); dst.append(med[k])
    H0 = None
    if len(ids) == 4:
        H0 = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)).astype(np.float64)

    if len(ids) < 2:
        return None
    # Corner predictor: exact H0 (4 tags) or a 2D similarity fitted to the centers
    # (>= 2 tags; Procrustes, with a reflection test when >= 3 tags). This way
    # corner matching works for any rotation (e.g. 180° inverted).
    if H0 is not None:
        predict = lambda pts: cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H0).reshape(-1, 2)  # noqa: E731
    else:
        predict = similarity_predictor(np.float64(src), np.float64(dst))

    # Corners: match each screen corner to the nearest predicted corner (order-agnostic)
    for d in dets:
        for k, cc in d.corners.items():
            scr = layout.corners[k]
            proj = predict(scr)
            order = [int(np.argmin(np.linalg.norm(cc - p, axis=1))) for p in proj]
            if len(set(order)) != 4:
                continue
            src.extend(scr.tolist()); dst.extend(cc[order].tolist())

    src_a, dst_a = np.float64(src), np.float64(dst)
    if len(src_a) < 4:
        return None
    if len(src_a) == 4:
        H = H0
    else:
        H, _ = cv2.findHomography(src_a, dst_a, 0)
        if H is None:
            H = H0
    if H is None:
        return None
    proj = cv2.perspectiveTransform(src_a.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - dst_a) ** 2, axis=1))))
    return HEstimate(H, len(ids), len(src_a), rms, med, dets[-1].t)


def orientation_check(H: np.ndarray, at: Tuple[float, float]) -> Tuple[Optional[bool], str]:
    """Look at the H Jacobian: correct orientation -> screen +x ~ camera +x and +y ~ +y."""
    x, y = at
    eps = 5.0
    p = cv2.perspectiveTransform(np.float64([[[x, y]], [[x + eps, y]], [[x, y + eps]]]), H).reshape(-1, 2)
    dx, dy = p[1] - p[0], p[2] - p[0]
    det = dx[0] * dy[1] - dx[1] * dy[0]
    if det < 0:
        return False, "MIRRORED (check hmirror/vflip)"
    if abs(dx[0]) >= abs(dx[1]):
        return (True, "OK (upright)") if dx[0] > 0 else (False, "INVERTED 180 deg -> press R")
    return False, "ROTATED 90 deg (check the mount / transpose)"


def fits(H: np.ndarray, r: Rect, screen: Tuple[int, int], margin: float) -> bool:
    if r.w < 40 or r.h < 40 or r.x < 0 or r.y < 0 or r.x + r.w > screen[0] or r.y + r.h > screen[1]:
        return False
    p = cv2.perspectiveTransform(r.corners().reshape(-1, 1, 2), H).reshape(-1, 2)
    return bool(np.all(p[:, 0] >= margin) and np.all(p[:, 0] <= CAM_W - margin)
                and np.all(p[:, 1] >= margin) and np.all(p[:, 1] <= CAM_H - margin))


def auto_fit(H: np.ndarray, screen: Tuple[int, int], margin: float = 10.0) -> Optional[Rect]:
    """Largest axis-aligned screen rectangle whose projection fits in the camera with a margin."""
    Hi = np.linalg.inv(H)
    c = cv2.perspectiveTransform(np.float64([[[CAM_W / 2, CAM_H / 2]]]), Hi).reshape(2)
    c[0] = np.clip(c[0], 30, screen[0] - 30); c[1] = np.clip(c[1], 30, screen[1] - 30)
    l, t, r, b = c[0] - 20, c[1] - 20, c[0] + 20, c[1] + 20
    rect = lambda l, t, r, b: Rect(int(round(l)), int(round(t)), int(round(r - l)), int(round(b - t)))  # noqa: E731
    if not fits(H, rect(l, t, r, b), screen, margin):
        return None
    for step in (64, 32, 16, 8, 4, 2, 1):
        grown = True
        while grown:
            grown = False
            for side in range(4):
                nl, nt, nr, nb = l - step * (side == 0), t - step * (side == 1), r + step * (side == 2), b + step * (side == 3)
                if fits(H, rect(nl, nt, nr, nb), screen, margin):
                    l, t, r, b = nl, nt, nr, nb
                    grown = True
    return rect(l, t, r, b)


# =============================================================================
#  Screen
# =============================================================================
def detect_screen_size() -> Tuple[int, int]:
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            if "*" in line:
                w, h = line.split()[0].split("x")
                return int(w), int(h.split("_")[0])
    except Exception:
        pass
    return 1920, 1080


# =============================================================================
#  Calibrator (GUI + logic)
# =============================================================================
class Calibrator:
    SETTLE_S = 0.6       # ignore detections right after a ROI change (camera latency)
    VISIBLE_WINDOW_S = 1.0

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out_path = Path(args.output)
        self.screen = tuple(int(v) for v in args.screen.lower().split("x")) if args.screen else detect_screen_size()
        SW, SH = self.screen
        prev = None
        if Path(args.output).exists() and not args.reset:
            try:
                prev = FovCalibration.load(Path(args.output))
            except Exception:
                prev = None
        if prev and (prev.screen_w, prev.screen_h) == (SW, SH):
            self.roi = Rect(prev.roi_x, prev.roi_y, prev.roi_w, prev.roi_h)
            self.tag_frac = prev.tag_frac
            self.rotate_cw = prev.rotate_cw if args.rotate is None else args.rotate == "cw"
        else:
            w, h = int(SW * 0.55), int(SH * 0.85)
            self.roi = Rect((SW - w) // 2, (SH - h) // 2, w, h)
            self.tag_frac = args.tag_frac
            self.rotate_cw = args.rotate != "ccw"
        self.step = 10
        self.show_preview = True
        self.fullscreen = True
        self.last_change = time.monotonic()
        self.msg, self.msg_t = "", 0.0
        self.H: Optional[HEstimate] = None
        self.H_fresh: Optional[HEstimate] = None   # estimated with the current layout
        self.canvas_scene: Optional[np.ndarray] = None
        self._canvas_lock = threading.Lock()
        self.state = CamState()
        self.saved = False
        self.auto_phase, self.auto_t = 0, time.monotonic()
        if args.mock:
            self.cam = MockCamera(self.state, self.get_scene, self.screen, self.rotate_cw, synchronous=args.headless)
        else:
            port = args.port or find_openmv_port()
            if not port:
                raise SystemExit("ERROR: no OpenMV detected on USB. Check the cable or use --mock.")
            self.cam = RealCamera(self.state, port, self.rotate_cw, preview_every=args.preview_every)

    # ----------------------------------------------------------------- helpers
    def say(self, msg: str) -> None:
        self.msg, self.msg_t = msg, time.monotonic()
        print(f"[calib] {msg}", flush=True)

    def get_scene(self) -> Optional[np.ndarray]:
        with self._canvas_lock:
            return self.canvas_scene

    def layout(self) -> TagLayout:
        return compute_layout(self.roi, self.tag_frac)

    def set_roi(self, r: Rect) -> None:
        SW, SH = self.screen
        w, h = int(np.clip(r.w, 120, SW)), int(np.clip(r.h, 120, SH))
        x, y = int(np.clip(r.x, 0, SW - w)), int(np.clip(r.y, 0, SH - h))
        new = Rect(x, y, w, h)
        if new != self.roi:
            self.roi = new
            self.changed()

    def changed(self) -> None:
        self.last_change = time.monotonic()
        self.H_fresh = None

    def valid_detections(self) -> List[Detection]:
        t_min = self.last_change + self.SETTLE_S
        with self.state.lock:
            return [d for d in self.state.history if d.t >= t_min]

    # ----------------------------------------------------------------- render
    def render_scene(self, vis: Dict[int, str]) -> np.ndarray:
        SW, SH = self.screen
        canvas = np.full((SH, SW, 3), 35, np.uint8)
        r = self.roi
        canvas[r.y:r.y + r.h, r.x:r.x + r.w] = 215
        # light grid to judge the framing
        for gx in np.linspace(r.x, r.x + r.w, 9)[1:-1]:
            cv2.line(canvas, (int(gx), r.y), (int(gx), r.y + r.h), (190, 190, 190), 1)
        for gy in np.linspace(r.y, r.y + r.h, 9)[1:-1]:
            cv2.line(canvas, (r.x, int(gy)), (r.x + r.w, int(gy)), (190, 190, 190), 1)
        cv2.drawMarker(canvas, (int(r.cx), int(r.cy)), (120, 120, 120), cv2.MARKER_CROSS, 40, 2)
        lay = self.layout()
        draw_tags(canvas, lay)
        cv2.rectangle(canvas, (r.x, r.y), (r.x + r.w - 1, r.y + r.h - 1), CYAN, 2)
        for tid, (ox, oy) in lay.origins.items():
            col = {"in": GREEN, "out": RED}.get(vis.get(tid, "wait"), YELLOW)
            q = lay.margin_px
            # Draw outside the white quiet zone so find_apriltags always sees a clean white margin
            thick = max(2, q // 4)
            pad = q + thick // 2
            cv2.rectangle(canvas, (ox - pad, oy - pad), (ox + lay.tag_px + pad, oy + lay.tag_px + pad), col, thick)
        return canvas

    def render_overlay(self, canvas: np.ndarray, vis: Dict[int, str]) -> None:
        SW, SH = self.screen
        r = self.roi
        left_w, right_w = r.x, SW - (r.x + r.w)
        big_side = "left" if left_w >= right_w else "right"
        big_w, small_w = max(left_w, right_w), min(left_w, right_w)

        with self.state.lock:
            st = self.state
            status, err, fps, info, preview = st.status, st.error, st.fps, dict(st.info), \
                (None if st.preview is None else st.preview.copy())

        # ---------------- HUD
        rot = "90 CW (transpose+hmirror)" if self.rotate_cw else "90 CCW (transpose+vflip)"
        tag_txt = " ".join(f"{k}:{'IN' if vis.get(k) == 'in' else ('OUT' if vis.get(k) == 'out' else '..')}" for k in TAG_IDS)
        h = self.H_fresh or self.H
        if h is not None:
            ok, otxt = orientation_check(h.H, (r.cx, r.cy))
            htxt = f"{'fresh' if h is self.H_fresh else 'prev.'} {h.n_tags} tags/{h.n_points} pts rms {h.rms:.2f}px"
        else:
            ok, otxt, htxt = None, "--", "none (need >= 2 visible tags)"
        lines = [
            ("FOV CALIBRATOR" + ("  [MOCK]" if self.args.mock else ""), WHITE),
            (f"cam: {getattr(self.cam, 'port', 'mock') or 'mock'}  fw {info.get('fw', '?')}", WHITE),
            (f"state: {status}", GREEN if status.startswith("streaming") else YELLOW),
            (f"cam FPS: {fps:5.1f}   canvas {info.get('width', '?')}x{info.get('height', '?')}", WHITE),
            (f"rotation: {rot}", WHITE),
            (f"tags {tag_txt}", GREEN if all(vis.get(k) == 'in' for k in TAG_IDS) else RED),
            (f"orientation: {otxt}", GREEN if ok else (RED if ok is False else WHITE)),
            (f"H: {htxt}", WHITE),
            (f"ROI x={r.x} y={r.y} w={r.w} h={r.h}  ({SW}x{SH})", CYAN),
            (f"marker {self.layout().tag_px}px  step {self.step}px", WHITE),
            ("", WHITE),
            ("arrows move | +/- scale | 1/2 w 3/4 h", (180, 180, 180)),
            ("5/6 marker | A autofit | R rotation", (180, 180, 180)),
            ("G restart cam | P preview | C centre", (180, 180, 180)),
            ("TAB step | F fullscreen | S SAVE | Q quit", (180, 180, 180)),
        ]
        if err:
            lines.append((f"ERR: {err}", RED))
        if self.msg and time.monotonic() - self.msg_t < 6:
            lines.append((self.msg, YELLOW))

        fs, lh = 0.38, 15
        hud_w = min(300, big_w - 10) if big_w >= 230 else 300
        hud_h = lh * len(lines) + 10
        draw_hud = True
        if big_w >= 230:
            hx = 5 if big_side == "left" else r.x + r.w + 5
            hy = 5
        else:
            # No sidebar space: place strictly inside the inner rectangle between the 4 tags
            lay = self.layout()
            pad = lay.tag_px + 2 * lay.margin_px + 6
            inner_w = max(0, r.w - 2 * pad)
            inner_h = max(0, r.h - 2 * pad)
            if inner_w >= 180 and inner_h >= 120:
                hud_w = min(hud_w, inner_w)
                hud_h = min(hud_h, inner_h)
                hx = int(r.cx - hud_w / 2)
                hy = int(r.cy - hud_h / 2)
            else:
                draw_hud = False
                hx, hy = 0, 0
        if draw_hud:
            hx, hy = max(0, hx), max(0, hy)
            hud_h = min(hud_h, SH - hy)
            hud_w = min(hud_w, SW - hx)
            sub = canvas[hy:hy + hud_h, hx:hx + hud_w]
            sub[:] = (sub * 0.25).astype(np.uint8)
            max_lines = max(0, (hud_h - 10) // lh)
            for i, (txt, col) in enumerate(lines[:max_lines]):
                cv2.putText(canvas, txt[:48], (hx + 6, hy + 15 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)

        # ---------------- camera preview (with H and the projected ROI)
        if not self.show_preview or preview is None:
            return
        pv = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR) if preview.ndim == 2 else preview.copy()
        if h is not None:
            quad = cv2.perspectiveTransform(r.corners().reshape(-1, 1, 2), h.H).reshape(-1, 2)
            cv2.polylines(pv, [np.int32(quad)], True, CYAN, 1)
        if small_w >= 90 and big_w >= 230:
            avail_w, avail_h = small_w - 10, SH - 10
            px0 = 5 if big_side == "right" else r.x + r.w + 5
            py0 = 5
        elif big_w >= 230 and SH - (hy + hud_h) >= 140:
            avail_w, avail_h = big_w - 10, SH - (hy + hud_h) - 15
            px0 = 5 if big_side == "left" else r.x + r.w + 5
            py0 = hy + hud_h + 8
        elif small_w >= 90:
            avail_w, avail_h = small_w - 10, SH - 10
            px0 = 5 if big_side == "right" else r.x + r.w + 5
            py0 = 5
        else:
            return
        sc = min(avail_w / pv.shape[1], avail_h / pv.shape[0], 2.0)
        if sc <= 0.2:
            return
        pv = cv2.resize(pv, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        ph, pw = pv.shape[:2]
        canvas[py0:py0 + ph, px0:px0 + pw] = pv
        cv2.rectangle(canvas, (px0 - 1, py0 - 1), (px0 + pw, py0 + ph), (90, 90, 90), 1)
        cv2.putText(canvas, "camera view", (px0 + 3, py0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ logic
    def update_estimates(self) -> Dict[int, str]:
        dets = self.valid_detections()
        now = time.monotonic()
        recent = [d for d in dets if d.t >= now - self.VISIBLE_WINDOW_S]
        vis: Dict[int, str] = {}
        if recent:
            seen = set().union(*[set(d.centers) for d in recent])
            for k in TAG_IDS:
                vis[k] = "in" if k in seen else "out"
        lay = self.layout()
        est = estimate_homography(lay, dets[-15:])
        if est is not None:
            self.H_fresh = est
            if self.H is None or est.n_tags >= self.H.n_tags or now - self.H.t > 2.0:
                self.H = est
        return vis

    def do_autofit(self) -> bool:
        h = self.H_fresh or self.H
        if h is None:
            self.say("Auto-fit: no homography yet (need >= 2 visible markers).")
            return False
        ok, otxt = orientation_check(h.H, (self.roi.cx, self.roi.cy))
        if ok is False:
            self.say(f"Auto-fit cancelled: orientation {otxt}.")
            return False
        r = auto_fit(h.H, self.screen, margin=self.args.margin)
        if r is None:
            self.say("Auto-fit: the camera centre falls outside the screen.")
            return False
        self.set_roi(r)
        self.say(f"Auto-fit -> ROI x={r.x} y={r.y} w={r.w} h={r.h}")
        return True

    def toggle_rotation(self) -> None:
        self.rotate_cw = not self.rotate_cw
        self.H, self.H_fresh = None, None
        self.changed()
        self.cam.request_restart(self.rotate_cw)
        self.say(f"Rotation -> {'90 CW' if self.rotate_cw else '90 CCW'}; restarting the script...")

    def save(self) -> bool:
        lay = self.layout()
        h = self.H_fresh
        all_vis = h is not None and h.n_tags == 4
        if h is None and self.H is not None:
            h = self.H
        ok = orientation_check(h.H, (self.roi.cx, self.roi.cy))[0] if h is not None else None
        H_roi = None
        if h is not None:
            T = np.array([[1, 0, self.roi.x], [0, 1, self.roi.y], [0, 0, 1]], np.float64)
            H_roi = h.H @ T
            H_roi /= H_roi[2, 2]
        with self.state.lock:
            fps = self.state.fps
            fw = self.state.info.get("fw")
            preview = None if self.state.preview is None else self.state.preview.copy()
        cfg = FovCalibration(
            mock=self.args.mock, firmware=fw,
            screen_w=self.screen[0], screen_h=self.screen[1],
            roi_x=self.roi.x, roi_y=self.roi.y, roi_w=self.roi.w, roi_h=self.roi.h,
            rotate_cw=self.rotate_cw,
            sensor=SensorOrientation(transpose=True, hmirror=self.rotate_cw, vflip=not self.rotate_cw),
            camera_w=CAM_W, camera_h=CAM_H,
            tag_frac=self.tag_frac, tag_size_px=lay.tag_px, tag_margin_px=lay.margin_px,
            tag_screen_centers={str(k): [float(v[0]), float(v[1])] for k, v in lay.centers.items()},
            tag_camera_centers=None if (h is None or h is not self.H_fresh) else
            {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in h.cam_centers.items()},
            all_tags_visible=bool(all_vis), orientation_ok=ok,
            homography_screen_to_cam=None if h is None else (h.H / h.H[2, 2]).tolist(),
            homography_roi_to_cam=None if H_roi is None else H_roi.tolist(),
            reprojection_rms_px=None if h is None else round(h.rms, 3),
            camera_fps=round(fps, 2),
            notes="" if all_vis else "WARNING: not all 4 markers were visible when saving.",
        )
        path = cfg.save(self.out_path)
        if preview is not None:
            cv2.imwrite(str(path.with_name(path.stem + "_camera.png")), preview)
        self.saved = True
        self.say(f"Saved {path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path}"
                 f" ({'4/4 markers' if all_vis else 'INCOMPLETE'}, rms={cfg.reprojection_rms_px})")
        return all_vis

    def auto_step(self, vis: Dict[int, str]) -> Optional[int]:
        """--auto mode. Returns an exit code when finished."""
        now = time.monotonic()
        el = now - self.auto_t
        h = self.H_fresh
        if self.auto_phase == 0:        # wait for camera data
            if h is not None and el > 1.5:
                ok, otxt = orientation_check(h.H, (self.roi.cx, self.roi.cy))
                if ok is False and "180" in otxt:
                    self.toggle_rotation()
                    self.auto_t = now
                    return None
                if self.do_autofit():
                    self.auto_phase, self.auto_t = 1, now
            elif el > 40:
                self.say("AUTO: no markers detected after 40 s.")
                return 2
        elif self.auto_phase in (1, 2):   # refine
            if h is not None and h.n_tags == 4 and el > 2.0:
                if self.auto_phase == 1:
                    self.do_autofit()
                    self.auto_phase, self.auto_t = 2, now
                else:
                    self.auto_phase, self.auto_t = 3, now
            elif el > 12:
                self.say("AUTO: markers not stable after auto-fit; shrinking 10%.")
                r = self.roi
                self.set_roi(Rect(int(r.x + r.w * 0.05), int(r.y + r.h * 0.05), int(r.w * 0.9), int(r.h * 0.9)))
                self.auto_t = now
        elif self.auto_phase == 3:        # stable measurement and save
            if h is not None and h.n_tags == 4 and el > 2.0:
                return 0 if self.save() else 1
            if el > 10:
                self.save()
                return 1
        return None

    # ------------------------------------------------------------------- keys
    def handle_key(self, k: int) -> bool:
        if k < 0:
            return True
        r, s = self.roi, self.step
        ch = k & 0xFFFF
        if k in KEY_LEFT or k == 0xFF51:
            self.set_roi(Rect(r.x - s, r.y, r.w, r.h))
        elif k in KEY_RIGHT or k == 0xFF53:
            self.set_roi(Rect(r.x + s, r.y, r.w, r.h))
        elif k in KEY_UP or k == 0xFF52:
            self.set_roi(Rect(r.x, r.y - s, r.w, r.h))
        elif k in KEY_DOWN or k == 0xFF54:
            self.set_roi(Rect(r.x, r.y + s, r.w, r.h))
        elif ch in (ord("+"), ord("="), 0xFFAB):
            self.scale(1.04, 1.04)
        elif ch in (ord("-"), ord("_"), 0xFFAD):
            self.scale(1 / 1.04, 1 / 1.04)
        elif ch == ord("1"):
            self.scale(1 / 1.04, 1.0)
        elif ch == ord("2"):
            self.scale(1.04, 1.0)
        elif ch == ord("3"):
            self.scale(1.0, 1 / 1.04)
        elif ch == ord("4"):
            self.scale(1.0, 1.04)
        elif ch == ord("5"):
            self.tag_frac = max(0.08, self.tag_frac - 0.01); self.changed()
        elif ch == ord("6"):
            self.tag_frac = min(0.40, self.tag_frac + 0.01); self.changed()
        elif ch == 9:
            self.step = {2: 10, 10: 40, 40: 2}[self.step]
        elif ch in (ord("a"), ord("A")):
            self.do_autofit()
        elif ch in (ord("r"), ord("R")):
            self.toggle_rotation()
        elif ch in (ord("g"), ord("G")):
            self.changed(); self.cam.request_restart(self.rotate_cw); self.say("Restarting the camera script...")
        elif ch in (ord("c"), ord("C")):
            SW, SH = self.screen
            self.set_roi(Rect((SW - r.w) // 2, (SH - r.h) // 2, r.w, r.h))
        elif ch in (ord("p"), ord("P")):
            self.show_preview = not self.show_preview
        elif ch in (ord("f"), ord("F")):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        elif ch in (ord("s"), ord("S")):
            self.save()
        elif ch in (ord("q"), ord("Q"), 27):
            return False
        return True

    def scale(self, fx: float, fy: float) -> None:
        r = self.roi
        w, h = r.w * fx, r.h * fy
        self.set_roi(Rect(int(round(r.cx - w / 2)), int(round(r.cy - h / 2)), int(round(w)), int(round(h))))

    # ------------------------------------------------------------------- loop
    def run(self) -> int:
        headless = self.args.headless
        if not headless:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        vis: Dict[int, str] = {}
        scene = self.render_scene(vis)
        with self._canvas_lock:
            self.canvas_scene = scene
        if not headless:
            cv2.imshow(WIN, scene)
            cv2.waitKey(300)  # show the markers BEFORE the camera locks its exposure
        if not (self.args.mock and headless):
            self.cam.start()
        print(f"[calib] screen {self.screen[0]}x{self.screen[1]}  ROI {self.roi}  rotation "
              f"{'CW' if self.rotate_cw else 'CCW'}  camera {'MOCK' if self.args.mock else getattr(self.cam, 'port', '')}",
              flush=True)
        code: Optional[int] = None
        frame = scene
        t_end = time.monotonic() + self.args.max_seconds if self.args.max_seconds else None
        last_status = ""
        try:
            while True:
                if self.args.mock and headless:
                    self.cam.step()          # synchronous: one capture per iteration
                    time.sleep(0.01)
                vis = self.update_estimates()
                scene = self.render_scene(vis)
                with self._canvas_lock:
                    self.canvas_scene = scene
                with self.state.lock:
                    st = f"{self.state.status} {self.state.error}"
                if st != last_status:
                    print(f"[cam] {st}", flush=True)
                    last_status = st
                if self.args.auto:
                    code = self.auto_step(vis)
                    if code is not None:
                        break
                if t_end and time.monotonic() > t_end:
                    code = 3
                    break
                if headless:
                    continue
                frame = scene.copy()
                self.render_overlay(frame, vis)
                cv2.imshow(WIN, frame)
                k = cv2.waitKeyEx(15)
                if not self.handle_key(k):
                    code = 0
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    code = 0
                    break
        except KeyboardInterrupt:
            code = 130
        finally:
            if self.args.dump_preview:
                with self.state.lock:
                    pv = None if self.state.preview is None else self.state.preview.copy()
                if pv is not None:
                    cv2.imwrite(self.args.dump_preview, pv)
                    if not headless:
                        cv2.imwrite(str(Path(self.args.dump_preview).with_suffix(".screen.png")), frame)
            self.cam.stop()
            if isinstance(self.cam, RealCamera):
                self.cam.join(timeout=3)
            if not headless:
                cv2.destroyAllWindows()
        return code or 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="virtual camera (no hardware)")
    ap.add_argument("--headless", action="store_true", help="no window (only with --mock)")
    ap.add_argument("--auto", action="store_true", help="auto-fit, save and exit")
    ap.add_argument("--port", default=None, help="serial port (autodetected by default)")
    ap.add_argument("--screen", default=None, help="screen resolution WxH (default: xrandr)")
    ap.add_argument("--rotate", choices=["cw", "ccw"], default=None, help="initial camera rotation")
    ap.add_argument("--tag-frac", type=float, default=0.25, help="marker side / min(roi_w, roi_h)")
    ap.add_argument("--margin", type=float, default=10.0, help="auto-fit safety margin (camera px)")
    ap.add_argument("--preview-every", type=int, default=3, help="JPEG preview every N frames (0 = off)")
    ap.add_argument("--output", default=str(DEFAULT_FOV_PATH))
    ap.add_argument("--reset", action="store_true", help="ignore the previous calibration")
    ap.add_argument("--dump-preview", default=None, help="on exit, save the last camera frame to this path")
    ap.add_argument("--max-seconds", type=float, default=0, help="time limit (0 = none)")
    args = ap.parse_args()
    if args.headless and not args.mock:
        ap.error("--headless needs --mock (the real camera has to see the window)")
    if args.headless and not (args.auto or args.max_seconds):
        ap.error("--headless needs --auto or --max-seconds")
    return Calibrator(args).run()


if __name__ == "__main__":
    sys.exit(main())
