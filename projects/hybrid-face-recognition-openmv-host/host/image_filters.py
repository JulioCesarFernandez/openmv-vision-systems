"""Host-side real-time lighting filters, digital sharpening, focus meter, and ISP profiles.

All filters run on CPU in < 1 ms on QVGA / ROI crops so they never slow down the H7.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ISP_PROFILE = PROJECT_ROOT / "config" / "camera_isp_profile.json"
ORIENTATIONS = ("cw90", "ccw90", "landscape", "flip180")


@dataclass
class CameraISPProfile:
    # Orientation
    orientation: str = "cw90"
    # OV5640 hardware ISP controls (H7, 0 CPU cost)
    auto_exposure: int = 1        # 0 or 1
    exp_ms: int = 20              # 1..100 ms (when auto_exposure == 0)
    auto_gain: int = 1            # 0 or 1
    gain_db: int = 6              # 0..24 dB (when auto_gain == 0)
    auto_wb: int = 1              # 0 or 1
    brightness: int = 0           # -3..+3
    contrast: int = 1             # -3..+3
    saturation: int = 0           # -3..+3
    # H7 on-chip pre-filter before HaarCascade (0=Off,1=CLAHE,2=HistEq,3=Sharp,4=Den+CLAHE)
    h7_filter: int = 0
    haar_thresh_pct: int = 72     # 35..95 -> 0.35..0.95
    preview_every: int = 15       # 0 = pure Architecture A (no full preview)
    jpeg_quality: int = 78        # 30..95
    # Host digital enhancement filters (applied to preview & face ROIs before YuNet/SFace)
    host_clahe_x10: int = 15      # 0..45 -> clip_limit 0.0..4.5 (0 = off)
    host_gamma_x100: int = 100    # 50..200 -> gamma 0.50..2.00 (100 = neutral)
    host_sharp_pct: int = 45      # 0..200% unsharp mask
    host_denoise: int = 0         # 0 or 1 (fast light denoise for high gain)

    def to_h7_commands(self) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = [
            ("ORIENT", self.orientation),
            ("BRI", str(self.brightness)),
            ("CON", str(self.contrast)),
            ("SAT", str(self.saturation)),
            ("AWB", str(1 if self.auto_wb else 0)),
            ("FLT", str(self.h7_filter)),
            ("HAAR", str(self.haar_thresh_pct)),
            ("PRV", str(self.preview_every)),
            ("Q", str(self.jpeg_quality)),
        ]
        if self.auto_exposure:
            cmds.append(("AE", "1"))
        else:
            cmds.append(("EXP", str(max(500, self.exp_ms * 1000))))
        if self.auto_gain:
            cmds.append(("AG", "1"))
        else:
            cmds.append(("GAIN", str(self.gain_db)))
        return cmds

    def save(self, path: Path = DEFAULT_ISP_PROFILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_ISP_PROFILE) -> "CameraISPProfile":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()


LIGHTING_PRESETS: dict[str, dict] = {
    "auto": dict(
        auto_exposure=1,
        auto_gain=1,
        auto_wb=1,
        brightness=0,
        contrast=1,
        saturation=0,
        h7_filter=0,
        host_clahe_x10=15,
        host_gamma_x100=100,
        host_sharp_pct=45,
        host_denoise=0,
    ),
    "low_light": dict(
        auto_exposure=0,
        exp_ms=55,
        auto_gain=0,
        gain_db=16,
        auto_wb=1,
        brightness=1,
        contrast=1,
        saturation=0,
        h7_filter=1,
        host_clahe_x10=25,
        host_gamma_x100=125,
        host_sharp_pct=60,
        host_denoise=1,
    ),
    "backlit": dict(
        auto_exposure=1,
        auto_gain=1,
        auto_wb=1,
        brightness=2,
        contrast=1,
        saturation=0,
        h7_filter=1,
        host_clahe_x10=32,
        host_gamma_x100=135,
        host_sharp_pct=65,
        host_denoise=0,
    ),
    "bright": dict(
        auto_exposure=0,
        exp_ms=6,
        auto_gain=0,
        gain_db=0,
        auto_wb=1,
        brightness=-1,
        contrast=1,
        saturation=0,
        h7_filter=0,
        host_clahe_x10=10,
        host_gamma_x100=85,
        host_sharp_pct=50,
        host_denoise=0,
    ),
}


class HostImageEnhancer:
    """Applies fast lighting, gamma, CLAHE, denoise, and sharpening filters on host CPU."""

    def __init__(self) -> None:
        self._gamma_cache_key: int = -1
        self._gamma_lut: Optional[np.ndarray] = None
        self._clahe_cache_key: int = -1
        self._clahe: Optional[cv2.CLAHE] = None

    def _get_gamma_lut(self, gamma_x100: int) -> np.ndarray:
        if gamma_x100 != self._gamma_cache_key or self._gamma_lut is None:
            gamma = max(0.30, gamma_x100 / 100.0)
            inv = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
            self._gamma_lut = table
            self._gamma_cache_key = gamma_x100
        return self._gamma_lut

    def _get_clahe(self, clip_x10: int) -> cv2.CLAHE:
        if clip_x10 != self._clahe_cache_key or self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=max(0.5, clip_x10 / 10.0), tileGridSize=(8, 8))
            self._clahe_cache_key = clip_x10
        return self._clahe

    def enhance(self, bgr: np.ndarray, profile: CameraISPProfile) -> np.ndarray:
        out = bgr

        # 1. Optional fast denoise for high-gain low light
        if profile.host_denoise:
            out = cv2.bilateralFilter(out, d=5, sigmaColor=35, sigmaSpace=35)

        # 2. Safe host-side Gamma LUT (brightens shadows when > 100, tames highlights when < 100)
        if profile.host_gamma_x100 != 100:
            lut = self._get_gamma_lut(profile.host_gamma_x100)
            out = cv2.LUT(out, lut)

        # 3. LAB L-channel CLAHE (evens out backlighting/shadows while keeping skin tones accurate)
        if profile.host_clahe_x10 > 0:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self._get_clahe(profile.host_clahe_x10).apply(l_ch)
            out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        # 4. Digital Unsharp Mask (focus / sharpness boost)
        if profile.host_sharp_pct > 0:
            amount = profile.host_sharp_pct / 100.0
            blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
            out = cv2.addWeighted(out, 1.0 + amount, blur, -amount, 0)

        return out


def compute_focus_score(bgr: np.ndarray) -> float:
    """Compute Laplacian variance sharpness metric (higher = sharper optical focus)."""
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    # Focus primarily on central 70% where the subject usually sits
    h, w = gray.shape[:2]
    if h >= 40 and w >= 40:
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(w * 0.15), int(w * 0.85)
        gray = gray[y0:y1, x0:x1]
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def classify_exposure(luma_mean: int) -> tuple[str, tuple[int, int, int]]:
    """Return human-readable exposure diagnostic and BGR color."""
    if luma_mean < 55:
        return "DARK", (60, 120, 255)
    if luma_mean > 205:
        return "OVEREXP", (50, 80, 255)
    return "OK", (80, 235, 110)
