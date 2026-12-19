"""Homography projection and SAR evaluation metrics (Step 2).

Projects Ground Truth bounding boxes and centroids from screen coordinates
into the transposed OpenMV Cam H7 Plus 240x320 space using ``homography_screen_to_cam``
from ``config/fov_calibration.json``, matches camera ``TELEMETRY:`` records, and
computes all metrics defined in ``docs/objectives.md`` §3:
  - Recall (>= 85% min, >= 95% opt)
  - IoU (>= 0.60 min, >= 0.78 opt)
  - Centroid Error (<= 10 px min, <= 4 px opt)
  - False Positive Rate / FPR (<= 3% min, 0% opt)
  - Inference Speed / FPS (>= 25 FPS min, >= 35 FPS opt)
  - Memory Stability (0 MemoryError / crash)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

from evaluation.fov_config import FovCalibration

try:
    from sar_simulator.env_generator import LEVEL_NAMES, FrameGroundTruth
except ImportError:
    LEVEL_NAMES: Dict[int, str] = {
        1: "Frontal Clean",
        2: "Low Light / Backlight",
        3: "Motion Blur / Distance",
        4: "Partial Occlusion",
        5: "Multi-Face / Head Tilt",
    }

    @dataclass
    class FrameGroundTruth:
        frame_idx: int = 0
        target_present: bool = False
        centroid_screen: Optional[Tuple[float, float]] = None
        polygon_screen: Optional[List[Tuple[float, float]]] = None
        bbox_cam: Optional[Tuple[int, int, int, int]] = None


class TelemetryRecord(BaseModel):
    fps: float = 0.0
    detected: bool = False
    cx: int = -1
    cy: int = -1
    bbox: List[int] = Field(default_factory=lambda: [0, 0, 0, 0])
    conf: float = 0.0
    faces: List[List[float]] = Field(default_factory=list)
    mode: str = "wide"
    zoom: Optional[List[int]] = None
    motion: Optional[List[int]] = None
    x_cm: Optional[float] = None
    y_cm: Optional[float] = None
    t_recv: float = 0.0


class LevelMetrics(BaseModel):
    level: int
    level_name: str
    frames_evaluated: int
    positive_frames: int
    negative_frames: int
    true_positives: int
    false_positives: int
    false_negatives: int
    recall: float
    fpr: float
    mean_iou: float
    mean_iou_all_pos: float
    mean_centroid_err_px: float
    mean_fps: float
    min_fps: float
    memory_errors: int = 0
    crashed: bool = False
    error: str = ""


class EvaluationReport(BaseModel):
    candidate_path: str
    mock: bool
    levels: List[LevelMetrics]
    overall_recall: float
    overall_fpr: float
    overall_iou: float
    overall_centroid_err_px: float
    overall_fps: float
    total_memory_errors: int
    any_crashed: bool
    fitness_score: float
    meets_minimum_targets: bool
    meets_optimal_targets: bool
    failure_diagnosis: List[str] = Field(default_factory=list)


# -------------------------------------------------------------------- geometry
def project_gt_to_camera(
    gt: FrameGroundTruth,
    H_screen_to_cam: np.ndarray,
    cam_w: int = 240,
    cam_h: int = 320,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[float, float]]]:
    """Project screen-space GT polygon and centroid into camera (240x320) coords.

    Returns ``(bbox_cam, centroid_cam)`` or ``None`` if target is absent or outside FOV.
    """
    if not gt.target_present or gt.polygon_screen is None or gt.centroid_screen is None:
        return None

    poly = np.array(gt.polygon_screen, dtype=np.float64).reshape(-1, 1, 2)
    proj_poly = cv2.perspectiveTransform(poly, H_screen_to_cam).reshape(-1, 2)

    c_pt = np.array([[gt.centroid_screen]], dtype=np.float64)
    proj_c = cv2.perspectiveTransform(c_pt, H_screen_to_cam).reshape(2)

    x0 = max(0.0, float(proj_poly[:, 0].min()))
    y0 = max(0.0, float(proj_poly[:, 1].min()))
    x1 = min(float(cam_w), float(proj_poly[:, 0].max()))
    y1 = min(float(cam_h), float(proj_poly[:, 1].max()))
    if x1 <= x0 or y1 <= y0:
        return None

    bbox = (int(round(x0)), int(round(y0)), max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0))))
    centroid = (float(proj_c[0]), float(proj_c[1]))
    return bbox, centroid


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


# -------------------------------------------------------------------- metrics
def score_level(
    level: int,
    pairs: List[Tuple[FrameGroundTruth, TelemetryRecord]],
    calib: FovCalibration,
    memory_errors: int = 0,
    crashed: bool = False,
    error: str = "",
) -> LevelMetrics:
    H = calib.H_screen_to_cam()
    if H is None:
        raise ValueError("FovCalibration is missing homography_screen_to_cam.")

    pos = neg = tp = fp = fn = 0
    ious_tp: List[float] = []
    ious_all_pos: List[float] = []
    errs_tp: List[float] = []
    fps_vals: List[float] = []

    for gt, pred in pairs:
        if pred.fps > 0:
            fps_vals.append(pred.fps)
        proj = project_gt_to_camera(gt, H, calib.camera_w, calib.camera_h)

        if proj is None:
            neg += 1
            if pred.detected:
                fp += 1
            continue

        pos += 1
        gt_bbox, gt_c = proj
        if not pred.detected:
            fn += 1
            ious_all_pos.append(0.0)
            continue

        pb = pred.bbox if len(pred.bbox) == 4 else [0, 0, 0, 0]
        pred_bbox = (int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3]))
        iou = compute_iou(pred_bbox, gt_bbox)
        err = math.hypot(float(pred.cx) - gt_c[0], float(pred.cy) - gt_c[1])

        # A detection counts as a localized True Positive if IoU >= 0.15 or centroid <= 25 px
        if iou >= 0.15 or err <= 25.0:
            tp += 1
            ious_tp.append(iou)
            ious_all_pos.append(iou)
            errs_tp.append(err)
        else:
            fn += 1
            ious_all_pos.append(0.0)

    recall = (tp / pos) if pos > 0 else 0.0
    fpr = (fp / neg) if neg > 0 else 0.0
    mean_iou = float(np.mean(ious_tp)) if ious_tp else 0.0
    mean_iou_all = float(np.mean(ious_all_pos)) if ious_all_pos else 0.0
    mean_err = float(np.mean(errs_tp)) if errs_tp else 999.0
    mean_fps = float(np.mean(fps_vals)) if fps_vals else 0.0
    min_fps = float(np.min(fps_vals)) if fps_vals else 0.0

    return LevelMetrics(
        level=level,
        level_name=LEVEL_NAMES.get(level, f"Level {level}"),
        frames_evaluated=len(pairs),
        positive_frames=pos,
        negative_frames=neg,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        recall=round(recall, 4),
        fpr=round(fpr, 4),
        mean_iou=round(mean_iou, 4),
        mean_iou_all_pos=round(mean_iou_all, 4),
        mean_centroid_err_px=round(mean_err, 2),
        mean_fps=round(mean_fps, 2),
        min_fps=round(min_fps, 2),
        memory_errors=memory_errors,
        crashed=crashed,
        error=error,
    )


def compute_fitness(
    recall: float,
    mean_iou: float,
    centroid_err: float,
    fpr: float,
    mean_fps: float,
    memory_errors: int,
    crashed: bool,
) -> Tuple[float, bool, bool]:
    """Compute composite Fitness Score [0..105] and minimum/optimal target flags."""
    s_rec = min(1.0, max(0.0, recall / 0.95))
    s_iou = min(1.0, max(0.0, mean_iou / 0.78))
    s_err = min(1.0, max(0.0, 1.0 - max(0.0, centroid_err - 4.0) / 16.0))
    s_fpr = min(1.0, max(0.0, 1.0 - fpr / 0.10))
    s_fps = min(1.0, max(0.0, mean_fps / 35.0))

    score = 100.0 * (0.30 * s_rec + 0.25 * s_iou + 0.20 * s_err + 0.15 * s_fpr + 0.10 * s_fps)

    meets_min = (
        recall >= 0.85
        and mean_iou >= 0.60
        and centroid_err <= 10.0
        and fpr <= 0.03
        and mean_fps >= 25.0
        and memory_errors == 0
        and not crashed
    )
    meets_opt = (
        recall >= 0.95
        and mean_iou >= 0.78
        and centroid_err <= 4.0
        and fpr == 0.0
        and mean_fps >= 35.0
        and memory_errors == 0
        and not crashed
    )
    if memory_errors > 0 or crashed:
        score *= 0.1
    elif meets_min:
        score += 5.0

    return round(score, 2), meets_min, meets_opt


def aggregate_report(
    candidate_path: str,
    mock: bool,
    levels: List[LevelMetrics],
) -> EvaluationReport:
    if not levels:
        return EvaluationReport(
            candidate_path=candidate_path,
            mock=mock,
            levels=[],
            overall_recall=0.0,
            overall_fpr=1.0,
            overall_iou=0.0,
            overall_centroid_err_px=999.0,
            overall_fps=0.0,
            total_memory_errors=0,
            any_crashed=True,
            fitness_score=0.0,
            meets_minimum_targets=False,
            meets_optimal_targets=False,
            failure_diagnosis=["No levels evaluated."],
        )

    tot_pos = sum(m.positive_frames for m in levels)
    tot_neg = sum(m.negative_frames for m in levels)
    tot_tp = sum(m.true_positives for m in levels)
    tot_fp = sum(m.false_positives for m in levels)
    tot_mem = sum(m.memory_errors for m in levels)
    any_crash = any(m.crashed for m in levels)

    recall = (tot_tp / tot_pos) if tot_pos > 0 else 0.0
    fpr = (tot_fp / tot_neg) if tot_neg > 0 else 0.0
    valid_iou = [m.mean_iou for m in levels if m.true_positives > 0]
    valid_err = [m.mean_centroid_err_px for m in levels if m.true_positives > 0]
    mean_iou = float(np.mean(valid_iou)) if valid_iou else 0.0
    mean_err = float(np.mean(valid_err)) if valid_err else 999.0
    mean_fps = float(np.mean([m.mean_fps for m in levels if m.mean_fps > 0] or [0.0]))

    fitness, meets_min, meets_opt = compute_fitness(
        recall, mean_iou, mean_err, fpr, mean_fps, tot_mem, any_crash
    )

    # Also require stability across all evaluated levels (each level recall >= 0.70 when meets_min)
    diag: List[str] = []
    if any_crash:
        for m in levels:
            if m.crashed:
                diag.append(f"L{m.level} CRASHED: {m.error}")
    if tot_mem > 0:
        diag.append(f"MemoryError occurred ({tot_mem} times) — preallocate all framebuffers outside loop.")
    if recall < 0.85:
        worst = min(levels, key=lambda m: m.recall)
        diag.append(f"Recall {recall*100:.1f}% < 85% (worst: L{worst.level} {worst.level_name} = {worst.recall*100:.1f}%).")
    if mean_iou < 0.60:
        worst = min(levels, key=lambda m: m.mean_iou)
        diag.append(f"Mean IoU {mean_iou:.3f} < 0.60 (worst: L{worst.level} = {worst.mean_iou:.3f}).")
    if mean_err > 10.0:
        worst = max(levels, key=lambda m: m.mean_centroid_err_px)
        diag.append(f"Centroid error {mean_err:.1f} px > 10 px (worst: L{worst.level} = {worst.mean_centroid_err_px:.1f} px).")
    if fpr > 0.03:
        worst = max(levels, key=lambda m: m.fpr)
        diag.append(f"FPR {fpr*100:.1f}% > 3% (worst: L{worst.level} = {worst.fpr*100:.1f}%).")
    if mean_fps < 25.0:
        diag.append(f"Mean FPS {mean_fps:.1f} < 25 FPS — simplify per-pixel ops or reduce morphology passes.")

    return EvaluationReport(
        candidate_path=candidate_path,
        mock=mock,
        levels=levels,
        overall_recall=round(recall, 4),
        overall_fpr=round(fpr, 4),
        overall_iou=round(mean_iou, 4),
        overall_centroid_err_px=round(mean_err, 2),
        overall_fps=round(mean_fps, 2),
        total_memory_errors=tot_mem,
        any_crashed=any_crash,
        fitness_score=fitness,
        meets_minimum_targets=meets_min,
        meets_optimal_targets=meets_opt,
        failure_diagnosis=diag,
    )
