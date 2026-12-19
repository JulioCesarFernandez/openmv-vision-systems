"""AprilTag fiducials (DICT_APRILTAG_36h11, IDs 0..3) for the active screen area.

Single source of truth for marker geometry: the FOV calibrator and the SAR
simulator draw the tags with these functions, so the screen coordinates used
for the homography match exactly what appears on the monitor.

Convention (screen and camera, once the orientation is correct):
    ID 0 = top-left, ID 1 = top-right, ID 2 = bottom-right, ID 3 = bottom-left
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import cv2
import numpy as np

TAG_IDS = (0, 1, 2, 3)
TAG_CELLS = 8  # 6x6 data bits + 1 black border bit per side (36h11 in OpenCV)
ARUCO_DICT_ID = cv2.aruco.DICT_APRILTAG_36h11


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def corners(self) -> np.ndarray:
        return np.array([[self.x, self.y], [self.x + self.w, self.y],
                         [self.x + self.w, self.y + self.h], [self.x, self.y + self.h]], np.float64)


@dataclass(frozen=True)
class TagLayout:
    tag_px: int                      # marker side (black border included)
    margin_px: int                   # white quiet zone between the ROI edge and the marker
    origins: Dict[int, Tuple[int, int]]   # top-left corner of each marker (screen)
    centers: Dict[int, Tuple[float, float]]
    corners: Dict[int, np.ndarray]   # 4x2 TL,TR,BR,BL of each marker (screen)


@lru_cache(maxsize=1)
def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)


@lru_cache(maxsize=64)
def tag_image(tag_id: int, side_px: int) -> np.ndarray:
    """Grayscale marker of side_px (rounded down to a multiple of 8 for crisp cells)."""
    cell = max(1, side_px // TAG_CELLS)
    base = cv2.aruco.generateImageMarker(aruco_dictionary(), tag_id, TAG_CELLS * cell, borderBits=1)
    if base.shape[0] != side_px:
        base = cv2.resize(base, (side_px, side_px), interpolation=cv2.INTER_NEAREST)
    return base


def compute_layout(roi: Rect, tag_frac: float = 0.25, min_tag_px: int = 48) -> TagLayout:
    side = int(max(min_tag_px, tag_frac * min(roi.w, roi.h)))
    side = max(TAG_CELLS, (side // TAG_CELLS) * TAG_CELLS)
    margin = max(6, side // 6)
    x0, y0 = roi.x + margin, roi.y + margin
    x1, y1 = roi.x + roi.w - margin - side, roi.y + roi.h - margin - side
    origins = {0: (x0, y0), 1: (x1, y0), 2: (x1, y1), 3: (x0, y1)}
    centers, corners = {}, {}
    for tid, (ox, oy) in origins.items():
        centers[tid] = (ox + side / 2.0, oy + side / 2.0)
        corners[tid] = np.array([[ox, oy], [ox + side, oy], [ox + side, oy + side], [ox, oy + side]], np.float64)
    return TagLayout(side, margin, origins, centers, corners)


def draw_tags(canvas: np.ndarray, layout: TagLayout, quiet_zone: bool = True, quiet_val: int = 255) -> None:
    """Paint the 4 markers (with a white quiet zone) onto a BGR or GRAY canvas."""
    H, W = canvas.shape[:2]
    q = layout.margin_px if quiet_zone else 0
    for tid, (ox, oy) in layout.origins.items():
        img = tag_image(tid, layout.tag_px)
        if quiet_val < 255:
            img = np.where(img > 128, quiet_val, 0).astype(np.uint8)
        if q:
            x0, y0 = max(0, ox - q), max(0, oy - q)
            x1, y1 = min(W, ox + layout.tag_px + q), min(H, oy + layout.tag_px + q)
            canvas[y0:y1, x0:x1] = quiet_val
        xs0, ys0 = max(0, ox), max(0, oy)
        xs1, ys1 = min(W, ox + layout.tag_px), min(H, oy + layout.tag_px)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        patch = img[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox]
        if canvas.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        canvas[ys0:ys1, xs0:xs1] = patch


def detect_tags_cv(gray: np.ndarray) -> Dict[int, Dict[str, list]]:
    """Detect 36h11 tags with OpenCV (used by the mock camera). Same format as CALIB."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(aruco_dictionary(), params)
    corners, ids, _ = det.detectMarkers(gray)
    out: Dict[int, Dict[str, list]] = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        i = int(i)
        if i not in TAG_IDS:
            continue
        pts = c.reshape(4, 2)
        out[i] = {"center": pts.mean(axis=0).tolist(), "corners": pts.tolist()}
    return out
