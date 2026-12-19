"""Schema and I/O for ``config/fov_calibration.json`` (shared by calibrator, simulator and evaluator)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOV_PATH = PROJECT_ROOT / "config" / "fov_calibration.json"
DEFAULT_INTRINSICS_PATH = PROJECT_ROOT / "config" / "camera_intrinsics.json"
DEFAULT_EXTRINSICS_PATH = PROJECT_ROOT / "config" / "floor_extrinsics.json"

Matrix3 = List[List[float]]


class SensorOrientation(BaseModel):
    transpose: bool = True
    hmirror: bool = True
    vflip: bool = False
    framesize: str = "QVGA"


class CameraIntrinsics(BaseModel):
    """Fixed lens + sensor intrinsics (calibrated once per camera/lens)."""

    version: int = 1
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    mock: bool = False
    firmware: Optional[str] = None
    camera_w: int = 240
    camera_h: int = 320
    rotate_mode: str = "ccw"  # "cw" | "ccw" | "none"
    sensor: SensorOrientation = Field(default_factory=lambda: SensorOrientation(transpose=True, hmirror=False, vflip=True))
    pattern_cols: int = 9
    pattern_rows: int = 6
    square_size_cm: float = 2.02
    screen_w_mm: Optional[float] = 345.0
    screen_h_mm: Optional[float] = 195.0
    num_views: int = 0
    camera_matrix: Matrix3
    dist_coeffs: List[float]
    reprojection_rms_px: float = 0.0
    lens_corr_strength: float = 1.0
    notes: str = ""

    def K(self) -> np.ndarray:
        return np.array(self.camera_matrix, dtype=np.float64)

    def D(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64)

    def save(self, path: Path = DEFAULT_INTRINSICS_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_INTRINSICS_PATH) -> "CameraIntrinsics":
        return cls.model_validate_json(Path(path).read_text())


class FloorExtrinsics(BaseModel):
    """Dynamic camera-to-floor extrinsics (recalibrated whenever tripod moves)."""

    version: int = 1
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    mock: bool = False
    firmware: Optional[str] = None
    intrinsics_used: bool = False
    camera_w: int = 240
    camera_h: int = 320
    rotate_mode: str = "ccw"
    floor_w_cm: float = 60.0
    floor_h_cm: float = 80.0
    tag_family: str = "tag36h11"
    tag_ids: List[int] = [0]
    mobile_tag_white_mm: float = 72.0
    mobile_tag_black_mm: float = 64.0
    tag_floor_cm: Dict[str, List[float]]
    tag_camera_px: Dict[str, List[float]]
    H_pix_to_cm: Matrix3
    H_cm_to_pix: Matrix3
    floor_poly_px: List[List[float]]
    reprojection_rms_cm: float = 0.0
    camera_height_cm: Optional[float] = None
    camera_tilt_deg: Optional[float] = None
    notes: str = ""

    def pix_to_cm_matrix(self) -> np.ndarray:
        return np.array(self.H_pix_to_cm, dtype=np.float64)

    def cm_to_pix_matrix(self) -> np.ndarray:
        return np.array(self.H_cm_to_pix, dtype=np.float64)

    def save(self, path: Path = DEFAULT_EXTRINSICS_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_EXTRINSICS_PATH) -> "FloorExtrinsics":
        return cls.model_validate_json(Path(path).read_text())


class FovCalibration(BaseModel):
    version: int = 1
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    mock: bool = False
    firmware: Optional[str] = None

    screen_w: int
    screen_h: int
    roi_x: int
    roi_y: int
    roi_w: int
    roi_h: int

    rotate_cw: bool = True
    sensor: SensorOrientation = Field(default_factory=SensorOrientation)
    camera_w: int = 240
    camera_h: int = 320

    tag_family: str = "tag36h11"
    tag_ids: List[int] = [0, 1, 2, 3]
    tag_frac: float = 0.25
    tag_size_px: int
    tag_margin_px: int
    tag_screen_centers: Dict[str, List[float]]
    tag_camera_centers: Optional[Dict[str, List[float]]] = None

    all_tags_visible: bool = False
    orientation_ok: Optional[bool] = None
    # Screen coordinates (px) -> camera coordinates (240x320 px)
    homography_screen_to_cam: Optional[Matrix3] = None
    # ROI coordinates (px, origin at roi_x, roi_y) -> camera coordinates
    homography_roi_to_cam: Optional[Matrix3] = None
    reprojection_rms_px: Optional[float] = None
    camera_fps: Optional[float] = None
    notes: str = ""

    # ------------------------------------------------------------ helpers
    def H_screen_to_cam(self) -> Optional[np.ndarray]:
        return None if self.homography_screen_to_cam is None else np.array(self.homography_screen_to_cam, np.float64)

    def H_roi_to_cam(self) -> Optional[np.ndarray]:
        return None if self.homography_roi_to_cam is None else np.array(self.homography_roi_to_cam, np.float64)

    def save(self, path: Path = DEFAULT_FOV_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_FOV_PATH) -> "FovCalibration":
        return cls.model_validate_json(Path(path).read_text())
