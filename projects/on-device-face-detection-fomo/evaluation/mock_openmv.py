"""Offline MicroPython/OpenMV Cam H7 Plus runtime shim for ``--mock`` evaluation.

Executes real OpenMV candidate scripts (e.g. ``openmv_firmware/base_template.py``
or LLM-synthesized scripts) without hardware by projecting frames from
``SAREnvironmentGenerator`` through ``homography_screen_to_cam`` into a 240x320
virtual OV5640 sensor, and providing compatible ``sensor``, ``image``, ``time``,
``gc``, ``math``, and ``ulab`` modules.
"""
from __future__ import annotations

import json
import math
import time as _pytime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


_ROI_UNSET = object()


class MockHaarCascade:
    """OpenMV ``image.HaarCascade`` compatible wrapper.

    Uses ``cv2.CascadeClassifier`` (OpenCV 4.x) when available, otherwise
    ``cv2.FaceDetectorYN`` if ``config/models/face_detection_yunet.onnx`` exists,
    and falls back to a pure OpenCV/NumPy frontal-face region detector on
    OpenCV 5.x so offline ``--mock`` runs require zero external model files.
    """

    _BUILTIN_MAP = {
        "frontalface": "haarcascade_frontalface_default.xml",
        "eye": "haarcascade_eye.xml",
    }

    def __init__(self, path: str, stages: int = 25):
        self.path = str(path)
        self.stages = int(stages)
        self._clf: Any = None
        self._backend: str = "heuristic"

        if hasattr(cv2, "CascadeClassifier"):
            xml_name = self._BUILTIN_MAP.get(self.path, self.path)
            candidates = [
                Path(xml_name),
                Path(getattr(cv2, "data", type("_", (), {"haarcascades": ""})).haarcascades) / xml_name,
            ]
            for cand in candidates:
                if cand.exists():
                    clf = cv2.CascadeClassifier(str(cand))
                    if not clf.empty():
                        self._clf = clf
                        self._backend = "haar"
                        break

        if self._clf is None and hasattr(cv2, "FaceDetectorYN"):
            yunet = Path(__file__).resolve().parent.parent / "config" / "models" / "face_detection_yunet.onnx"
            if yunet.exists():
                self._clf = cv2.FaceDetectorYN.create(str(yunet), "", (320, 240), 0.6, 0.3, 50)
                self._backend = "yunet"

    def detect(self, gray: np.ndarray, threshold: float, scale_factor: float) -> List[Tuple[int, int, int, int]]:
        if gray.size == 0:
            return []
        if self._backend == "haar" and self._clf is not None:
            sf = max(1.05, float(scale_factor))
            min_neighbors = max(1, int(round(float(threshold) * 5.0)))
            rects = self._clf.detectMultiScale(gray, scaleFactor=sf, minNeighbors=min_neighbors, minSize=(24, 24))
            return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]

        if self._backend == "yunet" and self._clf is not None:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            self._clf.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self._clf.detect(bgr)
            if faces is None:
                return []
            return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces if f[14] >= threshold * 0.8]

        # Pure NumPy/OpenCV Haar-like frontal-face fallback (dark eye band + brighter cheek/forehead)
        h, w = gray.shape[:2]
        if h < 24 or w < 24:
            return []
        g = gray.astype(np.float32)
        if float(np.std(g)) < 8.0:
            return []
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        mean_val = float(np.mean(blur))
        std_val = float(np.std(blur))
        mask = (blur > mean_val + 0.55 * std_val).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found: List[Tuple[int, int, int, int]] = []
        for idx in range(1, n_labels):
            bx, by, bw, bh, area = [int(v) for v in stats[idx]]
            if bw < 24 or bh < 24 or bw > int(w * 0.85) or bh > int(h * 0.85):
                continue
            asp = bw / float(max(1, bh))
            if not (0.60 <= asp <= 1.50):
                continue
            patch = g[by:by + bh, bx:bx + bw]
            c0, c1 = bw // 4, max(bw // 4 + 1, (bw * 3) // 4)
            forehead = float(np.mean(patch[max(0, bh // 12) : max(2, (bh * 3) // 10), c0:c1]))
            eyes = float(np.mean(patch[(bh * 3) // 10 : max(3, (bh * 55) // 100), bw // 6 : max(bw // 6 + 1, (bw * 5) // 6)]))
            cheeks = float(np.mean(patch[(bh * 55) // 100 : max(4, (bh * 78) // 100), c0:c1]))
            if (forehead - eyes) > 12.0 and (cheeks - eyes) > 8.0:
                found.append((bx, by, bw, bh))
        return found

    def __repr__(self) -> str:
        return f'{{"width":24, "height":24, "n_stages":{self.stages}, "backend":"{self._backend}"}}'


class _MockStop(BaseException):
    """Internal control-flow signal to exit a candidate's ``while True:`` loop."""


class MockBlob:
    def __init__(self, x: int, y: int, w: int, h: int, pixels: int, code: int = 1):
        self._x, self._y, self._w, self._h = int(x), int(y), int(w), int(h)
        self._pixels = int(pixels)
        self._code = int(code)

    def x(self) -> int:
        return self._x

    def y(self) -> int:
        return self._y

    def w(self) -> int:
        return self._w

    def h(self) -> int:
        return self._h

    def rect(self) -> Tuple[int, int, int, int]:
        return (self._x, self._y, self._w, self._h)

    def cx(self) -> int:
        return self._x + self._w // 2

    def cy(self) -> int:
        return self._y + self._h // 2

    def pixels(self) -> int:
        return self._pixels

    def area(self) -> int:
        return self._w * self._h

    def density(self) -> float:
        return self._pixels / float(max(1, self._w * self._h))

    def compactness(self) -> float:
        perim = 2.0 * (self._w + self._h)
        return min(1.0, (4.0 * math.pi * self._pixels) / max(1.0, perim * perim))

    def solidity(self) -> float:
        return self.density()

    def elongation(self) -> float:
        hi = max(self._w, self._h)
        lo = max(1, min(self._w, self._h))
        return max(0.0, 1.0 - lo / float(hi))

    def roundness(self) -> float:
        return 1.0 - self.elongation()

    def code(self) -> int:
        return self._code


class MockStats:
    def __init__(self, arr_1d: np.ndarray):
        self._a = arr_1d if arr_1d.size > 0 else np.zeros(1, dtype=np.float32)

    def mean(self) -> float:
        return float(np.mean(self._a))

    def median(self) -> float:
        return float(np.median(self._a))

    def stdev(self) -> float:
        return float(np.std(self._a))

    def min(self) -> float:
        return float(np.min(self._a))

    def max(self) -> float:
        return float(np.max(self._a))

    def l_mean(self) -> float:
        return self.mean()

    def l_median(self) -> float:
        return self.median()


class MockImage:
    """OpenMV ``image.Image`` compatible wrapper backed by a BGR uint8 numpy array."""

    def __init__(self, bgr: np.ndarray):
        self._bgr = bgr

    def width(self) -> int:
        return int(self._bgr.shape[1])

    def height(self) -> int:
        return int(self._bgr.shape[0])

    def size(self) -> int:
        return int(self._bgr.nbytes)

    def copy(self, roi: Optional[Tuple[int, int, int, int]] = None) -> "MockImage":
        if roi is not None:
            x, y, w, h = roi
            return MockImage(self._bgr[y:y + h, x:x + w].copy())
        return MockImage(self._bgr.copy())

    def replace(self, other: "MockImage") -> "MockImage":
        if other._bgr.shape != self._bgr.shape:
            raise OSError("Images not equal!")
        np.copyto(self._bgr, other._bgr)
        return self

    def difference(self, other: "MockImage") -> "MockImage":
        if other._bgr.shape != self._bgr.shape:
            raise OSError("Images not equal!")
        np.copyto(self._bgr, cv2.absdiff(self._bgr, other._bgr))
        return self

    def compressed(self, quality: int = 50) -> bytes:
        ok, buf = cv2.imencode(".jpg", self._bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else b""

    def to_jpeg(self, quality: int = 50, copy: bool = False) -> bytes:
        return self.compressed(quality=quality)

    def blend(self, other: "MockImage", alpha: int = 128, mask: Optional["MockImage"] = None) -> "MockImage":
        if other._bgr.shape != self._bgr.shape:
            raise OSError("Images not equal!")
        # OpenMV convention: alpha in 0..256 weights `self`; (256-alpha) weights `other`
        a = max(0.0, min(1.0, float(alpha) / 256.0))
        blended = cv2.addWeighted(self._bgr, a, other._bgr, 1.0 - a, 0.0)
        np.copyto(self._bgr, blended)
        return self

    def mean(self, size: int = 1, threshold: bool = False, offset: int = 0, invert: bool = False) -> "MockImage":
        k = max(3, 2 * int(size) + 1)
        np.copyto(self._bgr, cv2.blur(self._bgr, (k, k)))
        return self

    def median(self, size: int = 1, percentile: float = 0.5) -> "MockImage":
        k = max(3, 2 * int(size) + 1)
        np.copyto(self._bgr, cv2.medianBlur(self._bgr, k))
        return self

    def gaussian(self, size: int = 1, unsharp: bool = False) -> "MockImage":
        k = max(3, 2 * int(size) + 1)
        np.copyto(self._bgr, cv2.GaussianBlur(self._bgr, (k, k), 0))
        return self

    def erode(self, size: int = 1, threshold: int = 0) -> "MockImage":
        k = max(3, 2 * int(size) + 1)
        kernel = np.ones((k, k), np.uint8)
        np.copyto(self._bgr, cv2.erode(self._bgr, kernel))
        return self

    def dilate(self, size: int = 1, threshold: int = 0) -> "MockImage":
        k = max(3, 2 * int(size) + 1)
        kernel = np.ones((k, k), np.uint8)
        np.copyto(self._bgr, cv2.dilate(self._bgr, kernel))
        return self

    def histeq(self, adaptive: bool = False, clip_limit: float = -1.0) -> "MockImage":
        lab = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2LAB)
        if adaptive:
            clahe = cv2.createCLAHE(clipLimit=2.0 if clip_limit <= 0 else clip_limit, tileGridSize=(4, 4))
            lab[..., 0] = clahe.apply(lab[..., 0])
        else:
            lab[..., 0] = cv2.equalizeHist(lab[..., 0])
        np.copyto(self._bgr, cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        return self

    def gamma_corr(self, gamma: float = 1.0, contrast: float = 1.0, brightness: float = 0.0) -> "MockImage":
        arr = np.clip(self._bgr.astype(np.float32) / 255.0, 0.0, 1.0)
        if gamma != 1.0:
            arr = np.power(arr, 1.0 / max(1e-3, gamma))
        arr = np.clip(arr * contrast + brightness, 0.0, 1.0)
        np.copyto(self._bgr, (arr * 255.0).astype(np.uint8))
        return self

    def _mask_from_thresholds(self, thresholds: List[Tuple[int, ...]], invert: bool = False) -> np.ndarray:
        lab = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2LAB)
        L = (lab[..., 0].astype(np.float32) * (100.0 / 255.0))
        a = lab[..., 1].astype(np.int16) - 128
        b = lab[..., 2].astype(np.int16) - 128

        mask = np.zeros(self._bgr.shape[:2], dtype=np.uint8)
        for t in thresholds:
            if len(t) == 6:
                l_lo, l_hi, a_lo, a_hi, b_lo, b_hi = t
                m = (
                    (L >= l_lo) & (L <= l_hi)
                    & (a >= a_lo) & (a <= a_hi)
                    & (b >= b_lo) & (b <= b_hi)
                )
            elif len(t) == 2:
                g_lo, g_hi = t
                gray = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2GRAY)
                m = (gray >= g_lo) & (gray <= g_hi)
            else:
                continue
            mask[m] = 255
        if invert:
            mask = cv2.bitwise_not(mask)
        return mask

    def binary(self, thresholds: List[Tuple[int, ...]], invert: bool = False, zero: bool = False) -> "MockImage":
        mask = self._mask_from_thresholds(thresholds, invert=invert)
        if zero:
            self._bgr[mask == 0] = 0
        else:
            self._bgr[:] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return self

    def find_blobs(
        self,
        thresholds: List[Tuple[int, ...]],
        invert: bool = False,
        roi: Optional[Tuple[int, int, int, int]] = None,
        x_stride: int = 2,
        y_stride: int = 1,
        area_threshold: int = 10,
        pixels_threshold: int = 10,
        merge: bool = False,
        margin: int = 0,
        threshold_cb: Any = None,
        merge_cb: Any = None,
    ) -> List[MockBlob]:
        mask = self._mask_from_thresholds(thresholds, invert=invert)
        ox, oy = 0, 0
        if roi is not None:
            rx, ry, rw, rh = roi
            rx, ry = max(0, rx), max(0, ry)
            mask = mask[ry:ry + rh, rx:rx + rw]
            ox, oy = rx, ry

        # Emulate stride subsampling cleanly when strides > 1
        if x_stride > 1 or y_stride > 1:
            sub = mask[::max(1, y_stride), ::max(1, x_stride)]
            mask = cv2.resize(sub, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)

        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        raw: List[List[int]] = []
        for idx in range(1, n_labels):
            bx, by, bw, bh, area = [int(v) for v in stats[idx]]
            if area >= pixels_threshold and bw * bh >= area_threshold:
                raw.append([bx + ox, by + oy, bw, bh, area])

        if merge and len(raw) > 1:
            changed = True
            while changed:
                changed = False
                merged: List[List[int]] = []
                used = [False] * len(raw)
                for i in range(len(raw)):
                    if used[i]:
                        continue
                    ax, ay, aw, ah, ap = raw[i]
                    used[i] = True
                    for j in range(i + 1, len(raw)):
                        if used[j]:
                            continue
                        bx, by, bw, bh, bp = raw[j]
                        if (
                            ax - margin <= bx + bw
                            and ax + aw + margin >= bx
                            and ay - margin <= by + bh
                            and ay + ah + margin >= by
                        ):
                            nx0 = min(ax, bx)
                            ny0 = min(ay, by)
                            nx1 = max(ax + aw, bx + bw)
                            ny1 = max(ay + ah, by + bh)
                            ax, ay, aw, ah, ap = nx0, ny0, nx1 - nx0, ny1 - ny0, ap + bp
                            used[j] = True
                            changed = True
                    merged.append([ax, ay, aw, ah, ap])
                raw = merged

        blobs = [MockBlob(x, y, w, h, p) for x, y, w, h, p in raw]
        return blobs

    def find_features(
        self,
        cascade: MockHaarCascade,
        threshold: float = 0.5,
        scale_factor: float = 1.5,
        roi: Any = _ROI_UNSET,
    ) -> List[Tuple[int, int, int, int]]:
        if roi is None:
            raise TypeError("object 'NoneType' isn't a tuple or list")
        gray = self._bgr if self._bgr.ndim == 2 else cv2.cvtColor(self._bgr, cv2.COLOR_BGR2GRAY)
        ox, oy = 0, 0
        if roi is not _ROI_UNSET:
            rx, ry, rw, rh = [int(v) for v in roi]
            rx, ry = max(0, rx), max(0, ry)
            gray = gray[ry:ry + rh, rx:rx + rw]
            ox, oy = rx, ry
        if gray.size == 0:
            return []
        rects = cascade.detect(gray, threshold=threshold, scale_factor=scale_factor)
        return [(x + ox, y + oy, w, h) for (x, y, w, h) in rects]

    def get_statistics(self, roi: Any = _ROI_UNSET) -> MockStats:
        if roi is None:
            raise TypeError("object 'NoneType' isn't a tuple or list")
        sub = self._bgr if roi is _ROI_UNSET else self._bgr[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)
        return MockStats(lab[..., 0].astype(np.float32) * (100.0 / 255.0))

    def draw_rectangle(self, *args, color=(0, 255, 0), thickness=1, fill=False) -> "MockImage":
        if len(args) == 1:
            x, y, w, h = args[0]
        else:
            x, y, w, h = args[:4]
        bgr = (int(color[2]), int(color[1]), int(color[0])) if isinstance(color, (tuple, list)) else (255, 255, 255)
        cv2.rectangle(self._bgr, (int(x), int(y)), (int(x + w), int(y + h)), bgr, -1 if fill else int(thickness))
        return self

    def draw_cross(self, x: int, y: int, color=(0, 255, 0), size=5, thickness=1) -> "MockImage":
        bgr = (int(color[2]), int(color[1]), int(color[0])) if isinstance(color, (tuple, list)) else (255, 255, 255)
        cv2.drawMarker(self._bgr, (int(x), int(y)), bgr, cv2.MARKER_CROSS, int(size) * 2, int(thickness))
        return self

    def draw_circle(self, x: int, y: int, r: int, color=(0, 255, 0), thickness=1, fill=False) -> "MockImage":
        bgr = (int(color[2]), int(color[1]), int(color[0])) if isinstance(color, (tuple, list)) else (255, 255, 255)
        cv2.circle(self._bgr, (int(x), int(y)), int(r), bgr, -1 if fill else int(thickness))
        return self

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, color=(0, 255, 0), thickness=1) -> "MockImage":
        bgr = (int(color[2]), int(color[1]), int(color[0])) if isinstance(color, (tuple, list)) else (255, 255, 255)
        cv2.line(self._bgr, (int(x0), int(y0)), (int(x1), int(y1)), bgr, int(thickness))
        return self

    def draw_string(self, x: int, y: int, text: str, color=(255, 255, 255), scale: float = 1.0, **kw) -> "MockImage":
        bgr = (int(color[2]), int(color[1]), int(color[0])) if isinstance(color, (tuple, list)) else (255, 255, 255)
        cv2.putText(self._bgr, str(text), (int(x), int(y) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale, bgr, 1)
        return self


@dataclass
class MockRunResult:
    stdout_lines: List[str]
    per_snapshot_gt: List[Any]
    telemetry_pairs: List[Tuple[Any, str]]
    memory_errors: int = 0
    crashed: bool = False
    error: str = ""


class _MockImageModule:
    RGB565 = 2
    GRAYSCALE = 1
    TAG36H11 = 16
    Image = MockImage
    HaarCascade = MockHaarCascade


class _MockClock:
    def __init__(self, target_fps: float = 31.5, on_tick: Optional[Callable[[], None]] = None):
        self._target_fps = target_fps
        self._last = _pytime.perf_counter()
        self._fps = target_fps
        self._on_tick = on_tick

    def tick(self) -> None:
        if self._on_tick is not None:
            self._on_tick()
        now = _pytime.perf_counter()
        dt = max(1e-4, now - self._last)
        self._last = now
        # Combine realistic H7 compute budget (~30-35 FPS) with excessive-work penalty
        sim_dt = max(1.0 / self._target_fps, dt * 0.45)
        self._fps = 0.8 * self._fps + 0.2 * (1.0 / sim_dt)

    def fps(self) -> float:
        return float(self._fps)


class _MockTimeModule:
    def __init__(self, on_tick: Optional[Callable[[], None]] = None):
        self._t0 = _pytime.monotonic()
        self._on_tick = on_tick

    def clock(self) -> _MockClock:
        return _MockClock(on_tick=self._on_tick)

    def ticks_ms(self) -> int:
        return int((_pytime.monotonic() - self._t0) * 1000)

    def ticks_diff(self, a: int, b: int) -> int:
        return a - b

    def sleep_ms(self, ms: int) -> None:
        pass


class _MockGcModule:
    def collect(self) -> None:
        pass

    def mem_free(self) -> int:
        return 220000

    def mem_alloc(self) -> int:
        return 48000


class _MockUlabModule:
    numpy = np


class _MockSensorModule:
    RGB565 = 2
    GRAYSCALE = 1
    QVGA = 8
    HQVGA = 7
    VGA = 10

    def set_windowing(self, roi: Tuple[int, ...]) -> None:
        pass

    def get_exposure_us(self) -> int:
        return 30000

    def get_gain_db(self) -> float:
        return 6.0

    def __init__(
        self,
        next_cam_frame: Callable[[], Tuple[np.ndarray, Any]],
        max_snapshots: int,
        rotate_cw_expected: bool,
    ):
        self._next_cam_frame = next_cam_frame
        self._max_snapshots = max_snapshots
        self._rotate_cw_expected = rotate_cw_expected
        self._transpose = False
        self._hmirror = False
        self._vflip = False
        self._in_loop = False
        self._extra_fb_bytes = 0
        self._max_sdram_bytes = 24 * 1024 * 1024
        self.snapshots_taken = 0
        self.captured_gts: List[Any] = []
        self.current_gt: Any = None
        self.memory_errors = 0

    def reset(self) -> None:
        pass

    def set_pixformat(self, fmt: int) -> None:
        pass

    def set_framesize(self, fs: int) -> None:
        pass

    def set_transpose(self, v: bool) -> None:
        self._transpose = bool(v)

    def set_hmirror(self, v: bool) -> None:
        self._hmirror = bool(v)

    def set_vflip(self, v: bool) -> None:
        self._vflip = bool(v)

    def skip_frames(self, n: int = 0, time: int = 0) -> None:
        pass

    def set_auto_gain(self, enable: bool, gain_db: float = 0.0) -> None:
        pass

    def set_auto_whitebal(self, enable: bool, rgb_gain_db: Any = None) -> None:
        pass

    def set_auto_exposure(self, enable: bool, exposure_us: int = 0) -> None:
        pass

    def set_contrast(self, v: int) -> None:
        pass

    def set_brightness(self, v: int) -> None:
        pass

    def set_saturation(self, v: int) -> None:
        pass

    def width(self) -> int:
        # Match OpenMV fw 4.0.1 behavior: sensor.width() stays 320 even after set_transpose(True);
        # scripts must read img.width() / img.height() from sensor.snapshot().
        return 320

    def height(self) -> int:
        return 240

    def alloc_extra_fb(self, w: int, h: int, fmt: int) -> MockImage:
        need = int(w) * int(h) * (2 if fmt == self.RGB565 else 1)
        if self._in_loop or self._extra_fb_bytes + need > self._max_sdram_bytes:
            self.memory_errors += 1
            raise MemoryError("Extra framebuffer allocated inside loop or SDRAM exhausted")
        self._extra_fb_bytes += need
        return MockImage(np.zeros((h, w, 3), dtype=np.uint8))

    def snapshot(self) -> MockImage:
        # First snapshot outside loop (e.g. temporal_fb.replace(sensor.snapshot())) doesn't count
        if self.snapshots_taken >= self._max_snapshots:
            raise _MockStop()
        cam_bgr, gt = self._next_cam_frame()
        if self._transpose and ((self._hmirror and not self._rotate_cw_expected) or (self._vflip and self._rotate_cw_expected)):
            cam_bgr = cv2.rotate(cam_bgr, cv2.ROTATE_180)
        self.snapshots_taken += 1
        self.current_gt = gt
        self.captured_gts.append(gt)
        return MockImage(cam_bgr)


def run_mock_script(
    code: str,
    next_cam_frame: Callable[[], Tuple[np.ndarray, Any]],
    max_snapshots: int,
    rotate_cw_expected: bool,
) -> MockRunResult:
    """Execute a MicroPython candidate script in the mock OpenMV environment."""
    sensor_mod = _MockSensorModule(next_cam_frame, max_snapshots, rotate_cw_expected)
    stdout_lines: List[str] = []
    telemetry_pairs: List[Tuple[Any, str]] = []

    def _mark_in_loop() -> None:
        sensor_mod._in_loop = True

    def _mock_print(*args, **kwargs) -> None:
        line = " ".join(str(a) for a in args)
        stdout_lines.append(line)
        if line.startswith("TELEMETRY:") and sensor_mod.snapshots_taken > 0:
            telemetry_pairs.append((sensor_mod.current_gt, line))

    ns: Dict[str, Any] = {
        "__name__": "__main__",
        "sensor": sensor_mod,
        "image": _MockImageModule,
        "time": _MockTimeModule(on_tick=_mark_in_loop),
        "gc": _MockGcModule(),
        "math": math,
        "ulab": _MockUlabModule,
        "json": json,
        "print": _mock_print,
    }

    # Replace standard imports of OpenMV modules so `import sensor` binds our mocks
    real_import = __import__

    def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in ("sensor", "image", "time", "gc", "math", "ulab"):
            return ns[name]
        if name == "ubinascii":
            import binascii
            return binascii
        if name.startswith("ulab."):
            return _MockUlabModule.numpy
        return real_import(name, globals, locals, fromlist, level)

    ns["__builtins__"] = dict(__builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__)
    ns["__builtins__"]["__import__"] = _mock_import
    ns["__builtins__"]["print"] = _mock_print

    crashed = False
    error = ""
    try:
        compiled = compile(code, "<candidate_mock>", "exec")
        exec(compiled, ns)
    except _MockStop:
        pass
    except MemoryError as e:
        sensor_mod.memory_errors += 1
        crashed = True
        error = f"MemoryError: {e}"
    except Exception as e:
        crashed = True
        error = f"{type(e).__name__}: {e}"

    return MockRunResult(
        stdout_lines=stdout_lines,
        per_snapshot_gt=sensor_mod.captured_gts,
        telemetry_pairs=telemetry_pairs,
        memory_errors=sensor_mod.memory_errors,
        crashed=crashed,
        error=error,
    )
