"""Host semantic face engine: OpenCV YuNet (verification + 5 landmarks) + SFace (identity).

Runs purely on Intel CPU (AVX2) via OpenCV DNN without PyTorch dependencies.
Designed to process small JPEG ROI crops offloaded by OpenMV H7 Plus.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YUNET = PROJECT_ROOT / "models" / "face_detection_yunet.onnx"
DEFAULT_SFACE = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_GALLERY = PROJECT_ROOT / "config" / "face_gallery.json"

# Official OpenCV SFace cosine similarity threshold
SFACE_COSINE_THRESHOLD = 0.363


@dataclass
class FaceResult:
    verified: bool
    decode_ms: float
    yunet_ms: float
    sface_ms: float
    total_ms: float
    score: float = 0.0
    # Bounding box in ROI-local pixel coordinates
    bbox_roi: Optional[tuple[int, int, int, int]] = None
    # 5 facial landmarks [(x, y), ...] in ROI-local pixel coordinates
    landmarks_roi: Optional[list[tuple[float, float]]] = None
    identity: str = "Unknown"
    similarity: float = 0.0
    embedding: Optional[np.ndarray] = None


class FaceSemanticEngine:
    """Verifies Haar ROI crops with YuNet and identifies faces with SFace."""

    def __init__(
        self,
        yunet_path: Path = DEFAULT_YUNET,
        sface_path: Path = DEFAULT_SFACE,
        gallery_path: Path = DEFAULT_GALLERY,
        score_threshold: float = 0.60,
        cosine_threshold: float = SFACE_COSINE_THRESHOLD,
        min_roi_side: int = 120,
    ):
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        self.gallery_path = Path(gallery_path)
        self.cosine_threshold = cosine_threshold
        self.min_roi_side = min_roi_side

        if not self.yunet_path.exists():
            raise FileNotFoundError(f"YuNet ONNX model missing: {self.yunet_path}")
        if not self.sface_path.exists():
            raise FileNotFoundError(f"SFace ONNX model missing: {self.sface_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(self.yunet_path),
            "",
            (160, 160),
            score_threshold,
            0.3,
            5,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        self.gallery: dict[str, list[np.ndarray]] = {}
        self.load_gallery()

    # ------------------------------------------------------------- gallery I/O
    def load_gallery(self) -> None:
        self.gallery = {}
        if not self.gallery_path.exists():
            return
        data = json.loads(self.gallery_path.read_text(encoding="utf-8"))
        for name, vecs in data.items():
            self.gallery[name] = [np.asarray(v, dtype=np.float32).reshape(1, -1) for v in vecs]

    def save_gallery(self) -> None:
        self.gallery_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            name: [v.reshape(-1).tolist() for v in vecs]
            for name, vecs in self.gallery.items()
        }
        self.gallery_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def enroll(self, name: str, embedding: np.ndarray) -> int:
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        self.gallery.setdefault(name, []).append(vec)
        self.save_gallery()
        return len(self.gallery[name])

    def match_embedding(self, embedding: np.ndarray) -> tuple[str, float]:
        best_name = "Unknown"
        best_score = -1.0
        for name, vecs in self.gallery.items():
            for ref in vecs:
                score = float(
                    self.recognizer.match(embedding, ref, cv2.FaceRecognizerSF_FR_COSINE)
                )
                if score > best_score:
                    best_score = score
                    best_name = name
        if best_score >= self.cosine_threshold:
            return best_name, best_score
        return "Unknown", max(0.0, best_score)

    # --------------------------------------------------------------- inference
    def decode_jpeg(self, jpeg_bytes: bytes) -> tuple[Optional[np.ndarray], float]:
        t0 = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img, (time.perf_counter() - t0) * 1000.0

    def process_roi_jpeg(self, jpeg_bytes: bytes) -> tuple[Optional[np.ndarray], FaceResult]:
        t_start = time.perf_counter()
        crop, decode_ms = self.decode_jpeg(jpeg_bytes)
        if crop is None or crop.size == 0:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return None, FaceResult(False, decode_ms, 0.0, 0.0, total_ms)

        res = self.process_roi_bgr(crop, decode_ms=decode_ms)
        return crop, res

    def process_roi_bgr(self, crop: np.ndarray, decode_ms: float = 0.0) -> FaceResult:
        t_start = time.perf_counter()
        h, w = crop.shape[:2]

        # Upscale very small crops slightly so YuNet landmarks are rock-solid
        scale = 1.0
        work = crop
        if min(h, w) < self.min_roi_side:
            scale = self.min_roi_side / float(min(h, w))
            work = cv2.resize(
                crop,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_LINEAR,
            )

        wh, ww = work.shape[:2]
        t_yn = time.perf_counter()
        self.detector.setInputSize((ww, wh))
        _, faces = self.detector.detect(work)
        yunet_ms = (time.perf_counter() - t_yn) * 1000.0

        if faces is None or len(faces) == 0:
            total_ms = decode_ms + (time.perf_counter() - t_start) * 1000.0
            return FaceResult(
                verified=False,
                decode_ms=decode_ms,
                yunet_ms=yunet_ms,
                sface_ms=0.0,
                total_ms=total_ms,
            )

        # Pick highest-confidence face inside the ROI
        best = faces[int(np.argmax(faces[:, 14]))]
        score = float(best[14])

        # Run SFace alignment + 128-D feature extraction
        t_sf = time.perf_counter()
        aligned = self.recognizer.alignCrop(work, best)
        emb = self.recognizer.feature(aligned)
        identity, sim = self.match_embedding(emb)
        sface_ms = (time.perf_counter() - t_sf) * 1000.0

        inv = 1.0 / scale
        bx = int(round(best[0] * inv))
        by = int(round(best[1] * inv))
        bw = int(round(best[2] * inv))
        bh = int(round(best[3] * inv))
        lms = [(float(best[4 + 2 * i] * inv), float(best[5 + 2 * i] * inv)) for i in range(5)]

        total_ms = decode_ms + (time.perf_counter() - t_start) * 1000.0
        return FaceResult(
            verified=True,
            decode_ms=decode_ms,
            yunet_ms=yunet_ms,
            sface_ms=sface_ms,
            total_ms=total_ms,
            score=score,
            bbox_roi=(bx, by, bw, bh),
            landmarks_roi=lms,
            identity=identity,
            similarity=sim,
            embedding=emb,
        )
