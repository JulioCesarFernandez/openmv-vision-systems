"""SAR synthetic environment simulator and exact Ground Truth generator (Step 1).

Reads ``config/fov_calibration.json`` and renders the SAR scene + the 4 AprilTag
fiducials (36h11, IDs 0..3) strictly inside the calibrated active screen ROI so
everything fits within the OpenMV Cam H7 Plus field of view.

Implements the 5 progressive degradation levels from ``docs/objectives.md``:
  Level 1: Nominal scene (high-contrast international orange/red SAR target)
  Level 2: Atmospheric degradation (dynamic drifting smoke/fog + brightness/contrast shifts)
  Level 3: Optical degradation (Gaussian blur + sensor noise / vibration jitter)
  Level 4: Partial occlusion and warm-colored distractors (branches/debris up to 50%)
  Level 5: Combined SAR stress (dense smoke up to 70%, blur, erratic motion, occlusions, distractors)

Also includes deterministic target-absent / 100%-smoke frames so False Positive
Rate (FPR) can be measured accurately across every level.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.fov_config import DEFAULT_FOV_PATH, FovCalibration  # noqa: E402
from sar_simulator.fiducials import Rect, TagLayout, compute_layout, draw_tags  # noqa: E402

LEVEL_NAMES: Dict[int, str] = {
    1: "Nominal",
    2: "Atmospheric (Smoke & Fog)",
    3: "Optical (Blur & Noise)",
    4: "Occlusion & Distractors",
    5: "Combined SAR Stress",
}


@dataclass
class FrameGroundTruth:
    frame_idx: int
    level: int
    target_present: bool
    visible_fraction: float
    bbox_screen: Optional[Tuple[int, int, int, int]]       # (x, y, w, h)
    bbox_roi: Optional[Tuple[int, int, int, int]]          # (x, y, w, h)
    centroid_screen: Optional[Tuple[float, float]]         # (cx, cy)
    centroid_roi: Optional[Tuple[float, float]]            # (cx, cy)
    polygon_screen: Optional[List[List[float]]]            # 4 corners for homography projection
    smoke_opacity: float = 0.0
    blur_sigma: float = 0.0
    noise_std: float = 0.0
    occlusion_frac: float = 0.0
    num_distractors: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LevelConfig:
    level: int
    smoke_alpha_range: Tuple[float, float] = (0.0, 0.0)
    blackout_smoke_prob: float = 0.0    # 100% opaque smoke frames (target hidden)
    absent_prob: float = 0.15           # frames with no target spawned (for FPR)
    brightness_range: Tuple[float, float] = (1.0, 1.0)
    brightness_bias: Tuple[float, float] = (0.0, 0.0)
    blur_sigma_range: Tuple[float, float] = (0.0, 0.0)   # in screen pixels
    noise_std_range: Tuple[float, float] = (0.0, 0.0)
    jitter_px: float = 0.0
    occlusion_bars: int = 0
    num_distractors: int = 0
    speed_mult: float = 1.0
    erratic: bool = False


LEVEL_CONFIGS: Dict[int, LevelConfig] = {
    1: LevelConfig(level=1, absent_prob=0.15, speed_mult=1.0),
    2: LevelConfig(
        level=2,
        smoke_alpha_range=(0.20, 0.55),
        blackout_smoke_prob=0.08,
        absent_prob=0.12,
        brightness_range=(0.86, 1.12),
        brightness_bias=(-10.0, 10.0),
        speed_mult=1.1,
    ),
    3: LevelConfig(
        level=3,
        absent_prob=0.15,
        blur_sigma_range=(3.5, 9.5),     # ~0.7 to 2.0 px on 240x320 camera
        noise_std_range=(6.0, 16.0),
        jitter_px=4.0,
        speed_mult=1.2,
    ),
    4: LevelConfig(
        level=4,
        absent_prob=0.15,
        occlusion_bars=3,
        num_distractors=5,
        speed_mult=1.25,
    ),
    5: LevelConfig(
        level=5,
        smoke_alpha_range=(0.28, 0.70),
        blackout_smoke_prob=0.10,
        absent_prob=0.12,
        brightness_range=(0.84, 1.10),
        brightness_bias=(-10.0, 10.0),
        blur_sigma_range=(2.5, 6.5),
        noise_std_range=(5.0, 13.0),
        jitter_px=5.0,
        occlusion_bars=2,
        num_distractors=4,
        speed_mult=1.45,
        erratic=True,
    ),
}


def _fbm_texture(h: int, w: int, rng: np.random.Generator, octaves: Tuple[int, ...] = (64, 32, 16, 8)) -> np.ndarray:
    """Fast multi-scale value-noise texture in [0, 1] using cv2.resize."""
    acc = np.zeros((h, w), np.float32)
    weight_sum = 0.0
    for idx, cell in enumerate(octaves):
        gh = max(2, h // cell + 2)
        gw = max(2, w // cell + 2)
        grid = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        wt = 0.5 ** idx
        acc += wt * up
        weight_sum += wt
    acc /= max(1e-6, weight_sum)
    lo, hi = float(acc.min()), float(acc.max())
    return np.clip((acc - lo) / max(1e-6, hi - lo), 0.0, 1.0)


class SAREnvironmentGenerator:
    """Generates full-screen BGR frames + exact Ground Truth for a given SAR level."""

    def __init__(
        self,
        calib: FovCalibration,
        level: int = 1,
        seed: int = 42,
        terrain: str = "forest",
    ):
        if level not in LEVEL_CONFIGS:
            raise ValueError(f"Level must be 1..5, got {level}")
        self.calib = calib
        self.level = level
        self.cfg = LEVEL_CONFIGS[level]
        self.seed = seed
        self.rng = np.random.default_rng(seed + level * 1009)
        self.terrain = terrain

        self.sw, self.sh = calib.screen_w, calib.screen_h
        self.roi = Rect(calib.roi_x, calib.roi_y, calib.roi_w, calib.roi_h)
        self.layout: TagLayout = compute_layout(self.roi, calib.tag_frac)

        # Corner tag exclusion boxes in ROI coordinates (keep target clear of fiducials)
        q = self.layout.margin_px
        s = self.layout.tag_px
        self._tag_boxes_roi = [
            (ox - self.roi.x - q - 6, oy - self.roi.y - q - 6, s + 2 * q + 12, s + 2 * q + 12)
            for ox, oy in self.layout.origins.values()
        ]

        # Precompute static tiled textures for fast real-time rendering (>50 FPS)
        self._bg_roi = self._build_background(self.roi.h, self.roi.w)
        # Half-resolution smoke textures (smoke is low-frequency; 4x fewer pixels to blend)
        sh2, sw2 = max(16, self.roi.h // 2), max(16, self.roi.w // 2)
        self._smoke_tex_a = _fbm_texture(sh2, sw2, self.rng, octaves=(48, 24, 12))
        self._smoke_tex_b = _fbm_texture(sh2, sw2, self.rng, octaves=(60, 28, 14))
        self._noise_buf = np.empty((self.roi.h, self.roi.w, 3), np.int16)

        # Target state (in ROI coordinates)
        min_dim = min(self.roi.w, self.roi.h)
        self.target_w = max(56, int(round(min_dim * 0.14)))
        self.target_h = max(44, int(round(self.target_w * 0.76)))
        self.tx = self.roi.w * 0.45
        self.ty = self.roi.h * 0.60
        ang = float(self.rng.choice([0.55, 2.55, -0.65, -2.50]))
        base_speed = max(4.5, min_dim * 0.011) * self.cfg.speed_mult
        self.vx = base_speed * math.cos(ang)
        self.vy = base_speed * math.sin(ang)
        self.theta = float(self.rng.uniform(-0.35, 0.35))
        self.vtheta = float(self.rng.uniform(-0.025, 0.025))

        # Distractors & occlusion bars (ROI coordinates)
        self._distractors = self._init_distractors(self.cfg.num_distractors)
        self._bars = self._init_bars(self.cfg.occlusion_bars)

        self.frame_idx = 0

    # ------------------------------------------------------------------ assets
    def _build_background(self, h: int, w: int) -> np.ndarray:
        n1 = _fbm_texture(h, w, self.rng, octaves=(72, 32, 14))
        n2 = _fbm_texture(h, w, self.rng, octaves=(24, 10, 5))
        bg = np.zeros((h, w, 3), np.float32)
        if self.terrain == "maritime":
            bg[..., 0] = 108 + 45 * n1 + 22 * n2   # B
            bg[..., 1] = 82 + 30 * n1 + 14 * n2    # G
            bg[..., 2] = 40 + 18 * n1 + 10 * n2    # R
        else:
            bg[..., 0] = 48 + 26 * n1 + 14 * n2    # B
            bg[..., 1] = 86 + 46 * n1 + 24 * n2    # G
            bg[..., 2] = 44 + 24 * n1 + 12 * n2    # R
        return np.clip(bg, 0, 255).astype(np.uint8)

    def _init_distractors(self, count: int) -> List[dict]:
        items = []
        palette = [
            (38, 76, 112),   # bark / brown
            (42, 86, 118),   # dull ochre
            (55, 84, 108),   # dry leaf
            (48, 66, 102),   # dark rust rock
        ]
        for i in range(count):
            rw = int(self.rng.integers(24, 52))
            rh = int(self.rng.integers(20, 44))
            items.append({
                "x": float(self.rng.uniform(rw, self.roi.w - rw)),
                "y": float(self.rng.uniform(rh, self.roi.h - rh)),
                "vx": float(self.rng.uniform(-2.5, 2.5)),
                "vy": float(self.rng.uniform(-2.5, 2.5)),
                "w": rw,
                "h": rh,
                "color": palette[i % len(palette)],
                "angle": float(self.rng.uniform(0, 180)),
            })
        return items

    def _init_bars(self, count: int) -> List[dict]:
        bars = []
        for i in range(count):
            horizontal = (i % 2 == 0)
            bars.append({
                "pos": float(self.rng.uniform(0.25, 0.75)) * (self.roi.h if horizontal else self.roi.w),
                "vel": float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(2.5, 5.5)),
                "thick": int(self.rng.integers(22, 38)),
                "horizontal": horizontal,
                "angle": float(self.rng.uniform(-18, 18)),
                "color": (int(self.rng.integers(22, 42)), int(self.rng.integers(32, 52)), int(self.rng.integers(28, 48))),
            })
        return bars

    # ------------------------------------------------------------------ physics
    def _hits_tag(self, cx: float, cy: float, half_w: float, half_h: float) -> bool:
        x0, y0, x1, y1 = cx - half_w, cy - half_h, cx + half_w, cy + half_h
        for bx, by, bw, bh in self._tag_boxes_roi:
            if x1 > bx and x0 < bx + bw and y1 > by and y0 < by + bh:
                return True
        return False

    def _step_target(self) -> None:
        if self.cfg.erratic and self.frame_idx % 8 == 0:
            self.vx += float(self.rng.normal(0, 2.2))
            self.vy += float(self.rng.normal(0, 2.2))
            spd = math.hypot(self.vx, self.vy)
            max_spd = min(self.roi.w, self.roi.h) * 0.025
            min_spd = min(self.roi.w, self.roi.h) * 0.008
            if spd > max_spd:
                self.vx *= max_spd / spd
                self.vy *= max_spd / spd
            elif spd < min_spd and spd > 1e-6:
                self.vx *= min_spd / spd
                self.vy *= min_spd / spd

        hw = max(self.target_w, self.target_h) * 0.56
        margin = 14.0
        nx = self.tx + self.vx
        if nx - hw < margin or nx + hw > self.roi.w - margin or self._hits_tag(nx, self.ty, hw, hw):
            self.vx = -self.vx
            nx = self.tx + self.vx
        ny = self.ty + self.vy
        if ny - hw < margin or ny + hw > self.roi.h - margin or self._hits_tag(nx, ny, hw, hw):
            self.vy = -self.vy
            ny = self.ty + self.vy

        self.tx = float(np.clip(nx, margin + hw, self.roi.w - margin - hw))
        self.ty = float(np.clip(ny, margin + hw, self.roi.h - margin - hw))
        self.theta += self.vtheta
        if abs(self.theta) > 0.65:
            self.vtheta = -self.vtheta

    def _step_distractors_and_bars(self) -> None:
        for d in self._distractors:
            d["x"] += d["vx"]
            d["y"] += d["vy"]
            if d["x"] < 20 or d["x"] > self.roi.w - 20:
                d["vx"] = -d["vx"]
                d["x"] = float(np.clip(d["x"], 20, self.roi.w - 20))
            if d["y"] < 20 or d["y"] > self.roi.h - 20:
                d["vy"] = -d["vy"]
                d["y"] = float(np.clip(d["y"], 20, self.roi.h - 20))

        for b in self._bars:
            limit = self.roi.h if b["horizontal"] else self.roi.w
            b["pos"] += b["vel"]
            if b["pos"] < 40 or b["pos"] > limit - 40:
                b["vel"] = -b["vel"]
                b["pos"] = float(np.clip(b["pos"], 40, limit - 40))

    # ------------------------------------------------------------------ drawing
    def _draw_sar_target(self, roi_img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Draw an international-orange SAR rescue raft / lifejacket and return its 4x2 ROI corners."""
        cx, cy = self.tx, self.ty
        w, h = float(self.target_w), float(self.target_h)
        cos_t, sin_t = math.cos(self.theta), math.sin(self.theta)
        R = np.array([[cos_t, -sin_t], [sin_t, cos_t]], np.float64)

        def xform(pts_local: np.ndarray) -> np.ndarray:
            return np.round((pts_local @ R.T) + np.array([cx, cy])).astype(np.int32)

        half_w, half_h = w * 0.5, h * 0.5
        outer_local = np.array([
            [-half_w * 0.85, -half_h],
            [half_w * 0.85, -half_h],
            [half_w, -half_h * 0.45],
            [half_w, half_h * 0.45],
            [half_w * 0.85, half_h],
            [-half_w * 0.85, half_h],
            [-half_w, half_h * 0.45],
            [-half_w, -half_h * 0.45],
        ], np.float64)
        outer_pts = xform(outer_local)
        cv2.fillPoly(roi_img, [outer_pts], (20, 96, 255))       # vibrant SAR orange-red
        cv2.fillPoly(mask, [outer_pts], 255)
        cv2.polylines(roi_img, [outer_pts], True, (14, 68, 225), 2, cv2.LINE_AA)

        inner_pts = xform(outer_local * 0.58)
        cv2.fillPoly(roi_img, [inner_pts], (18, 78, 238))

        for sx in (-half_w * 0.62, half_w * 0.62):
            stripe = np.array([
                [sx - 4, -half_h * 0.52],
                [sx + 4, -half_h * 0.52],
                [sx + 4, half_h * 0.52],
                [sx - 4, half_h * 0.52],
            ], np.float64)
            cv2.fillPoly(roi_img, [xform(stripe)], (230, 240, 245))

        box_local = np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]], np.float64)
        return (box_local @ R.T) + np.array([cx, cy])

    def _apply_smoke(self, roi_img: np.ndarray, alpha_peak: float) -> np.ndarray:
        h, w = roi_img.shape[:2]
        sh2, sw2 = self._smoke_tex_a.shape
        t1 = np.roll(self._smoke_tex_a, shift=(self.frame_idx % sh2, (self.frame_idx * 2) % sw2), axis=(0, 1))
        t2 = np.roll(self._smoke_tex_b, shift=((self.frame_idx * 1) % sh2, (-self.frame_idx * 1) % sw2), axis=(0, 1))
        density_half = 0.55 * t1 + 0.45 * t2
        alpha_half = np.clip(alpha_peak * (0.20 + 0.80 * density_half), 0.0, 0.94)
        alpha = cv2.resize(alpha_half, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        inv = 1.0 - alpha
        out = roi_img * inv + alpha * np.float32(165.0)
        return out.astype(np.uint8)

    def _is_target_absent_frame(self) -> Tuple[bool, bool]:
        """Deterministic schedule of target-absent / 100%-smoke frames for FPR testing."""
        period = 24
        pos = self.frame_idx % period
        n_abs = max(2, int(round(period * self.cfg.absent_prob)))
        if pos >= period - n_abs:
            return False, False
        if self.cfg.blackout_smoke_prob > 0:
            b_len = max(2, int(round(period * self.cfg.blackout_smoke_prob)))
            if 10 <= pos < 10 + b_len:
                return True, True
        return True, False

    def next_frame(self) -> Tuple[np.ndarray, FrameGroundTruth]:
        """Render the next full-screen frame and return ``(bgr_frame, ground_truth)``."""
        self._step_target()
        self._step_distractors_and_bars()

        roi_img = self._bg_roi.copy()
        target_mask = np.zeros((self.roi.h, self.roi.w), np.uint8)
        occl_mask = np.zeros((self.roi.h, self.roi.w), np.uint8)

        for d in self._distractors:
            center = (int(round(d["x"])), int(round(d["y"])))
            axes = (d["w"] // 2, d["h"] // 2)
            cv2.ellipse(roi_img, center, axes, d["angle"], 0, 360, d["color"], -1, cv2.LINE_AA)

        spawn_target, full_smoke = self._is_target_absent_frame()
        corners_roi: Optional[np.ndarray] = None
        if spawn_target:
            corners_roi = self._draw_sar_target(roi_img, target_mask)

        for b in self._bars:
            if b["horizontal"]:
                dy = math.tan(math.radians(b["angle"])) * (self.roi.w * 0.5)
                pts = np.array([
                    [0, b["pos"] - b["thick"] / 2 - dy],
                    [self.roi.w, b["pos"] - b["thick"] / 2 + dy],
                    [self.roi.w, b["pos"] + b["thick"] / 2 + dy],
                    [0, b["pos"] + b["thick"] / 2 - dy],
                ], np.int32)
            else:
                dx = math.tan(math.radians(b["angle"])) * (self.roi.h * 0.5)
                pts = np.array([
                    [b["pos"] - b["thick"] / 2 - dx, 0],
                    [b["pos"] + b["thick"] / 2 - dx, 0],
                    [b["pos"] + b["thick"] / 2 + dx, self.roi.h],
                    [b["pos"] - b["thick"] / 2 + dx, self.roi.h],
                ], np.int32)
            cv2.fillPoly(roi_img, [pts], b["color"])
            cv2.fillPoly(occl_mask, [pts], 255)

        if self.cfg.brightness_range != (1.0, 1.0) or self.cfg.brightness_bias != (0.0, 0.0):
            phase = 0.5 + 0.5 * math.sin(self.frame_idx * 0.17)
            c_lo, c_hi = self.cfg.brightness_range
            b_lo, b_hi = self.cfg.brightness_bias
            gain = c_lo + (c_hi - c_lo) * phase
            bias = b_lo + (b_hi - b_lo) * math.cos(self.frame_idx * 0.11)
            roi_img = cv2.convertScaleAbs(roi_img, alpha=gain, beta=bias)

        smoke_opacity = 0.0
        if full_smoke:
            smoke_opacity = 1.0
            roi_img[:] = (205, 210, 212)
        elif self.cfg.smoke_alpha_range[1] > 0:
            s_lo, s_hi = self.cfg.smoke_alpha_range
            smoke_opacity = s_lo + (s_hi - s_lo) * (0.5 + 0.5 * math.sin(self.frame_idx * 0.13))
            roi_img = self._apply_smoke(roi_img, smoke_opacity)

        blur_sigma = 0.0
        if self.cfg.jitter_px > 0:
            jx = float(self.rng.normal(0, self.cfg.jitter_px))
            jy = float(self.rng.normal(0, self.cfg.jitter_px))
            M = np.float32([[1, 0, jx], [0, 1, jy]])
            roi_img = cv2.warpAffine(roi_img, M, (self.roi.w, self.roi.h), borderMode=cv2.BORDER_REFLECT101)
            if corners_roi is not None:
                corners_roi = corners_roi + np.array([jx, jy])
                target_mask = cv2.warpAffine(target_mask, M, (self.roi.w, self.roi.h))

        if self.cfg.blur_sigma_range[1] > 0:
            b_lo, b_hi = self.cfg.blur_sigma_range
            blur_sigma = b_lo + (b_hi - b_lo) * (0.5 + 0.5 * math.sin(self.frame_idx * 0.19))
            k = max(3, int(round(blur_sigma * 3)) | 1)
            roi_img = cv2.GaussianBlur(roi_img, (k, k), blur_sigma)

        noise_std = 0.0
        if self.cfg.noise_std_range[1] > 0:
            n_lo, n_hi = self.cfg.noise_std_range
            noise_std = float(self.rng.uniform(n_lo, n_hi))
            cv2.randn(self._noise_buf, (0, 0, 0), (noise_std, noise_std, noise_std))
            roi_img = cv2.add(roi_img, self._noise_buf, dtype=cv2.CV_8U)

        target_present = False
        visible_fraction = 0.0
        occlusion_frac = 0.0
        bbox_roi = bbox_screen = None
        centroid_roi = centroid_screen = None
        polygon_screen = None

        if spawn_target and not full_smoke and corners_roi is not None:
            total_px = int(np.count_nonzero(target_mask))
            vis_mask = cv2.bitwise_and(target_mask, cv2.bitwise_not(occl_mask))
            vis_px = int(np.count_nonzero(vis_mask))
            if total_px > 0 and vis_px > 0:
                visible_fraction = vis_px / float(total_px)
                occlusion_frac = 1.0 - visible_fraction
                if visible_fraction >= 0.30:
                    target_present = True
                    ys, xs = np.where(target_mask > 0 if visible_fraction >= 0.45 else vis_mask > 0)
                    rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                    bbox_roi = (rx0, ry0, rx1 - rx0, ry1 - ry0)
                    bbox_screen = (self.roi.x + rx0, self.roi.y + ry0, rx1 - rx0, ry1 - ry0)
                    rcx, rcy = float(xs.mean()), float(ys.mean())
                    centroid_roi = (round(rcx, 2), round(rcy, 2))
                    centroid_screen = (round(self.roi.x + rcx, 2), round(self.roi.y + rcy, 2))
                    polygon_screen = [
                        [float(self.roi.x + rx0), float(self.roi.y + ry0)],
                        [float(self.roi.x + rx1), float(self.roi.y + ry0)],
                        [float(self.roi.x + rx1), float(self.roi.y + ry1)],
                        [float(self.roi.x + rx0), float(self.roi.y + ry1)],
                    ]

        canvas = np.full((self.sh, self.sw, 3), 25, np.uint8)
        canvas[self.roi.y:self.roi.y + self.roi.h, self.roi.x:self.roi.x + self.roi.w] = roi_img
        draw_tags(canvas, self.layout, quiet_val=175)
        cv2.rectangle(canvas, (self.roi.x, self.roi.y),
                      (self.roi.x + self.roi.w - 1, self.roi.y + self.roi.h - 1), (160, 160, 160), 1)

        gt = FrameGroundTruth(
            frame_idx=self.frame_idx,
            level=self.level,
            target_present=target_present,
            visible_fraction=round(visible_fraction, 3),
            bbox_screen=bbox_screen,
            bbox_roi=bbox_roi,
            centroid_screen=centroid_screen,
            centroid_roi=centroid_roi,
            polygon_screen=polygon_screen,
            smoke_opacity=round(smoke_opacity, 3),
            blur_sigma=round(blur_sigma, 2),
            noise_std=round(noise_std, 2),
            occlusion_frac=round(occlusion_frac, 3),
            num_distractors=self.cfg.num_distractors,
        )
        self.frame_idx += 1
        return canvas, gt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(DEFAULT_FOV_PATH), help="path to fov_calibration.json")
    ap.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5], help="SAR degradation level")
    ap.add_argument("--terrain", choices=["forest", "maritime"], default="forest")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until Q/ESC)")
    ap.add_argument("--fps", type=float, default=30.0, help="target display FPS")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show-gt", action="store_true", help="draw Ground Truth overlay (NOT for real cam eval)")
    ap.add_argument("--dump-dir", default=None, help="save frames & ground_truth.json to this directory")
    ap.add_argument("--headless", action="store_true", help="do not open an OpenCV window")
    args = ap.parse_args()

    calib = FovCalibration.load(Path(args.calib))
    gen = SAREnvironmentGenerator(calib, level=args.level, seed=args.seed, terrain=args.terrain)

    dump_dir = Path(args.dump_dir) if args.dump_dir else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
    gt_log: List[dict] = []

    win = "SAR-EDGE-FORGE Simulator"
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    period = 1.0 / max(1.0, args.fps)
    try:
        while args.frames == 0 or gen.frame_idx < args.frames:
            t0 = time.monotonic()
            canvas, gt = gen.next_frame()
            gt_log.append(gt.to_dict())

            if dump_dir:
                cv2.imwrite(str(dump_dir / f"L{gen.level}_f{gt.frame_idx:04d}.png"), canvas)

            if not args.headless:
                vis = canvas.copy() if args.show_gt else canvas
                if args.show_gt:
                    if gt.target_present and gt.bbox_screen and gt.centroid_screen:
                        bx, by, bw, bh = gt.bbox_screen
                        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                        cv2.drawMarker(vis, (int(gt.centroid_screen[0]), int(gt.centroid_screen[1])),
                                       (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
                    cv2.putText(vis, f"L{gt.level} ({LEVEL_NAMES[gt.level]}) f={gt.frame_idx} present={gt.target_present} vis={gt.visible_fraction:.2f}",
                                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(win, vis)
                wait_ms = max(1, int((period - (time.monotonic() - t0)) * 1000))
                k = cv2.waitKey(wait_ms) & 0xFF
                if k in (ord("q"), ord("Q"), 27):
                    break
                if ord("1") <= k <= ord("5"):
                    gen = SAREnvironmentGenerator(calib, level=k - ord("0"), seed=args.seed, terrain=args.terrain)
    finally:
        if not args.headless:
            cv2.destroyAllWindows()

    if dump_dir:
        (dump_dir / "ground_truth.json").write_text(json.dumps(gt_log, indent=2))
    print(f"[sim] Generated {len(gt_log)} frames at level {gen.level} ({LEVEL_NAMES[gen.level]}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
