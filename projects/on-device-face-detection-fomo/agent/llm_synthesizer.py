"""LLM + evolutionary MicroPython synthesizer for SAR-EDGE-FORGE (Step 3).

Supports:
  1. Static MicroPython safety & contract validator (AST + forbidden-API + loop-alloc checks).
  2. External LLM backend via HTTPS (OpenAI / Anthropic when API key env vars
     are set and ``backend="auto"`` or ``"llm"``).
  3. Built-in diagnostic evolutionary synthesizer (``backend="heuristic"`` or
     automatic fallback) that mutates algorithm architecture and parameters based
     directly on per-level ``EvaluationReport`` metrics and failure diagnosis.
"""
from __future__ import annotations

import ast
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from evaluation.metrics import EvaluationReport

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
FORBIDDEN_IMPORTS = {"cv2", "numpy", "scipy", "PIL", "torch", "sklearn", "pygame", "matplotlib"}
ALLOWED_IMPORTS = {"sensor", "image", "time", "math", "gc", "pyb", "ulab", "ustruct", "ujson", "json", "tf", "ubinascii"}


@dataclass
class SynthesisResult:
    code: str
    tag: str
    rationale: str
    backend_used: str
    validation_warnings: List[str]


def validate_micropython_candidate(code: str) -> Tuple[bool, List[str]]:
    """Verify syntax, MicroPython imports, framebuffer allocation safety, and contract."""
    issues: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"SyntaxError at line {e.lineno}: {e.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in ALLOWED_IMPORTS:
                    issues.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IMPORTS or root not in ALLOWED_IMPORTS:
                issues.append(f"Disallowed from-import: {node.module}")

    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "alloc_extra_fb":
                    issues.append("sensor.alloc_extra_fb() called inside while loop (MemoryError risk).")

    if "set_transpose" not in code:
        issues.append("Missing sensor.set_transpose(True) for 90-deg mount.")
    if "TELEMETRY:" not in code:
        issues.append("Missing TELEMETRY: stdout contract.")
    if "sensor.width()" in code or "sensor.height()" in code:
        issues.append("Uses sensor.width()/height() instead of img.width()/height() (broken in fw 4.0.1 after transpose).")

    fatal = [i for i in issues if i.startswith(("SyntaxError", "Disallowed", "Missing", "sensor.alloc_extra_fb"))]
    return len(fatal) == 0, issues


def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _call_openai_compatible(system: str, user: str, api_key: str, base_url: str, model: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    return _extract_code_block(data["choices"][0]["message"]["content"])


def _call_anthropic(system: str, user: str, api_key: str, model: str) -> str:
    payload = json.dumps({
        "model": model,
        "max_tokens": 4096,
        "temperature": 0.3,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    return _extract_code_block(data["content"][0]["text"])


def _try_llm_synthesis(current_code: str, report: EvaluationReport, history: List[dict]) -> Optional[str]:
    sys_prompt = (PROMPTS_DIR / "system_prompt.md").read_text() if (PROMPTS_DIR / "system_prompt.md").exists() else ""
    mut_prompt = (PROMPTS_DIR / "mutation_prompt.md").read_text() if (PROMPTS_DIR / "mutation_prompt.md").exists() else ""

    summary_hist = "\n".join(
        f"- Gen {h['gen']} ({h['tag']}): fitness={h['fitness']:.2f}, recall={h['recall']*100:.1f}%, "
        f"iou={h['iou']:.3f}, err={h['err']:.2f}px, fpr={h['fpr']*100:.1f}%, fps={h['fps']:.1f}"
        for h in history[-5:]
    )
    user_msg = (
        f"{mut_prompt}\n\n"
        f"## History\n{summary_hist}\n\n"
        f"## Current Evaluation Report\n```json\n{json.dumps(report.model_dump(), indent=2)}\n```\n\n"
        f"## Current Script\n```python\n{current_code}\n```\n"
    )

    openai_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
    if openai_key:
        base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        return _call_openai_compatible(sys_prompt, user_msg, openai_key, base_url, model)

    anth_key = os.environ.get("ANTHROPIC_API_KEY")
    if anth_key:
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        return _call_anthropic(sys_prompt, user_msg, anth_key, model)

    return None


@dataclass
class _Genome:
    core_l_min: int = 16
    core_l_max: int = 90
    core_a_min: int = 18
    core_b_min: int = -4
    smoke_l_min: int = 12
    smoke_l_max: int = 92
    smoke_a_min: int = 11
    smoke_b_min: int = -12
    core_min_px: int = 20
    smoke_min_px: int = 24
    merge_margin: int = 12
    min_density: float = 0.25
    max_aspect: float = 3.2
    use_kinematic_gate: bool = True
    gate_radius_px: int = 44
    confirm_frames: int = 1
    use_temporal_blend: bool = False
    blend_alpha: int = 200
    stride_x: int = 2
    stride_y: int = 1
    adaptive_l_boost: bool = True
    isp_saturation: int = 3
    isp_contrast: int = 1
    isp_brightness: int = 1
    track_a_min: int = 10
    track_b_min: int = -12


def _render_micropython_from_genome(g: _Genome, rotate_cw: bool) -> str:
    """Emit clean, self-contained MicroPython firmware from the evolved genome."""
    return f'''# SAR-EDGE-FORGE synthesized MicroPython firmware (OpenMV Cam H7 Plus)
# Strategy: Dual-tier LAB (core + smoke-adaptive) + geometric distractor filter + kinematic tracker

import sensor
import image
import time
import math
import gc

ROTATE_90_CW = {repr(rotate_cw)}
SEARCH_ROI = None  # None = full 240x320 FOV (standalone Phase 2); patched during HIL bench eval

sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)  # 320x240 -> transposed to 240x320

sensor.set_transpose(True)
if ROTATE_90_CW:
    sensor.set_hmirror(True)
else:
    sensor.set_vflip(True)

try:
    sensor.set_saturation({g.isp_saturation})
    sensor.set_contrast({g.isp_contrast})
    sensor.set_brightness({g.isp_brightness})
except Exception:
    pass

sensor.skip_frames(time=1500)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

_init_img = sensor.snapshot()
IMG_W = _init_img.width()
IMG_H = _init_img.height()
_ACTIVE_ROI = (0, 0, IMG_W, IMG_H) if SEARCH_ROI is None else SEARCH_ROI

# Pre-allocate SDRAM auxiliary buffer outside loop (0 MemoryError)
temporal_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.RGB565)
temporal_fb.replace(_init_img)

CORE_THRESH = [({g.core_l_min}, {g.core_l_max}, {g.core_a_min}, 127, {g.core_b_min}, 127)]
SMOKE_THRESH = [({g.smoke_l_min}, {g.smoke_l_max}, {g.smoke_a_min}, 127, {g.smoke_b_min}, 127)]
TRACK_THRESH = [(10, 96, {g.track_a_min}, 127, {g.track_b_min}, 127)]

CORE_MIN_PX = {g.core_min_px}
SMOKE_MIN_PX = {g.smoke_min_px}
MERGE_MARGIN = {g.merge_margin}
MIN_DENSITY = {g.min_density:.2f}
MAX_ASPECT = {g.max_aspect:.2f}
USE_KINEMATIC_GATE = {repr(g.use_kinematic_gate)}
GATE_RADIUS_SQ = {g.gate_radius_px * g.gate_radius_px}
CONFIRM_FRAMES = {g.confirm_frames}
USE_TEMPORAL_BLEND = {repr(g.use_temporal_blend)}
BLEND_ALPHA = {g.blend_alpha}
STRIDE_X = {g.stride_x}
STRIDE_Y = {g.stride_y}
ADAPTIVE_L_BOOST = {repr(g.adaptive_l_boost)}

track_active = False
track_hits = 0
blend_streak = 0
track_cx = -1.0
track_cy = -1.0
track_vx = 0.0
track_vy = 0.0

clock = time.clock()
frame_count = 0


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
    # Reject saturated white/incandescent light sources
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


while True:
    clock.tick()
    img = sensor.snapshot()

    if USE_TEMPORAL_BLEND:
        img.blend(temporal_fb, alpha=BLEND_ALPHA)
        temporal_fb.replace(img)

    pred_x = track_cx + track_vx
    pred_y = track_cy + track_vy
    has_pred = track_active

    # Pass 1: high-purity international-orange core (rejects muted distractors)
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

    # Pass 2: smoke-tolerant fallback when core is attenuated by heavy smoke/fog
    if not valid:
        smoke_thresh = SMOKE_THRESH
        if ADAPTIVE_L_BOOST:
            st = img.get_statistics(roi=_ACTIVE_ROI)
            if st.l_mean() > 50:
                smoke_thresh = [(20, 96, max(8, {g.smoke_a_min} - 2), 127, {g.smoke_b_min - 2}, 127)]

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

    # Pass 3: strict track-continuity fallback inside a tight 64x64 predicted box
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

    # Pass 4: 1-frame SDRAM temporal_fb anti-PWM / smoke-wisp bridge (max 1 consecutive frame)
    used_temporal = False
    if not valid and has_pred and track_hits >= 2 and blend_streak == 0:
        rx0, ry0 = _ACTIVE_ROI[0], _ACTIVE_ROI[1]
        rx1, ry1 = rx0 + _ACTIVE_ROI[2], ry0 + _ACTIVE_ROI[3]
        rx = max(rx0, int(pred_x) - 28)
        ry = max(ry0, int(pred_y) - 28)
        rw = min(rx1 - rx, 56)
        rh = min(ry1 - ry, 56)
        if rw > 16 and rh > 16:
            img.blend(temporal_fb, alpha=BLEND_ALPHA)
            # Require stronger chroma (a>=14) on blended frame so empty-forest transitions stay 0% FPR
            blend_thresh = [(12, 96, max(14, SMOKE_THRESH[0][2] + 3), 127, SMOKE_THRESH[0][4], 127)]
            b_blobs = img.find_blobs(
                blend_thresh,
                roi=(rx, ry, rw, rh),
                x_stride=1,
                y_stride=1,
                pixels_threshold=max(16, SMOKE_MIN_PX - 4),
                area_threshold=max(16, SMOKE_MIN_PX - 4),
                merge=True,
                margin=MERGE_MARGIN,
            )
            valid = [b for b in b_blobs if _blob_ok(b, img)]
            used_temporal = len(valid) > 0

    fps = clock.fps()

    if valid:
        if is_core_hit:
            temporal_fb.replace(img)
            blend_streak = 0
        elif used_temporal:
            blend_streak += 1
        else:
            blend_streak = 0
        best = max(valid, key=lambda b: _score_blob(b, pred_x, pred_y, has_pred, is_core_hit))
        cx = best.cx()
        cy = best.cy()
        x, y, w, h = best.rect()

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
            conf = min(1.0, best.density() * (1.25 if is_core_hit else 0.95))
            img.draw_rectangle(x, y, w, h, color=(0, 255, 0), thickness=2)
            img.draw_cross(cx, cy, color=(0, 255, 0), size=6)
            img.draw_string(4, 4, "SAR LOCK | FPS: %.1f" % fps, color=(0, 255, 0))
            print(
                'TELEMETRY:{{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f}}'
                % (fps, cx, cy, x, y, w, h, conf)
            )
        else:
            img.draw_string(4, 4, "ACQUIRING | FPS: %.1f" % fps, color=(255, 220, 0))
            print(
                'TELEMETRY:{{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0}}'
                % fps
            )
    else:
        track_active = False
        track_hits = 0
        blend_streak = 0
        track_vx = 0.0
        track_vy = 0.0
        img.draw_string(4, 4, "SCANNING | FPS: %.1f" % fps, color=(255, 60, 60))
        print(
            'TELEMETRY:{{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0}}'
            % fps
        )

    frame_count += 1
    if frame_count % 100 == 0:
        gc.collect()
'''


class LLMSynthesizer:
    """Synthesizes improved MicroPython candidates from evaluation reports."""

    def __init__(self, backend: str = "auto", rotate_cw: bool = False):
        self.backend = backend
        self.rotate_cw = rotate_cw
        self._genome = _Genome()

    def _mutate_genome_from_report(self, gen_idx: int, report: EvaluationReport) -> Tuple[str, str]:
        g = self._genome
        reasons: List[str] = []
        tag_parts: List[str] = []

        if gen_idx == 1:
            g.use_temporal_blend = False
            g.confirm_frames = 1
            tag_parts.append("duallab_kin")
            reasons.append(
                "Replaced unconditional temporal_fb blend (which caused ghost FPs on empty frames) "
                "with dual-tier core+smoke LAB segmentation and kinematic blob scoring."
            )
        else:
            lvl_map: Dict[int, object] = {m.level: m for m in report.levels}
            l2 = lvl_map.get(2)
            l4 = lvl_map.get(4)
            l5 = lvl_map.get(5)

            need_fpr_fix = report.overall_fpr > 0.03
            if need_fpr_fix:
                g.blend_alpha = min(228, g.blend_alpha + 10)
                g.smoke_a_min = min(20, g.smoke_a_min + 2)
                g.smoke_b_min = min(6, g.smoke_b_min + 2)
                g.track_a_min = min(20, g.track_a_min + 3)
                g.smoke_min_px = min(40, g.smoke_min_px + 4)
                tag_parts.append("fpr_tight")
                reasons.append(f"Raised blend_alpha={g.blend_alpha} & tightened smoke/track gates to cut FPR ({report.overall_fpr*100:.1f}%).")

            if not need_fpr_fix and ((l2 and l2.recall < 0.85) or (l5 and l5.recall < 0.80) or report.overall_recall < 0.88):
                g.smoke_a_min = max(10, g.smoke_a_min - 1)
                g.smoke_b_min = max(-15, g.smoke_b_min - 2)
                g.track_a_min = max(8, g.track_a_min - 2)
                g.core_l_min = max(10, g.core_l_min - 2)
                g.smoke_min_px = max(16, g.smoke_min_px - 2)
                g.core_min_px = max(14, g.core_min_px - 2)
                g.adaptive_l_boost = True
                tag_parts.append("smoke_boost")
                reasons.append("Relaxed smoke/track chroma floor and enabled adaptive boost.")

            if report.overall_iou < 0.68 or (l4 and l4.mean_iou < 0.65):
                if l4 and l4.mean_iou < 0.65:
                    g.merge_margin = min(16, g.merge_margin + 2)
                    tag_parts.append("merge_up")
                    reasons.append(f"Increased merge margin to {g.merge_margin}px for partial occlusions.")
                elif not need_fpr_fix:
                    g.core_a_min = max(16, g.core_a_min - 2)
                    g.core_b_min = max(-6, g.core_b_min - 2)
                    g.stride_x = 1
                    tag_parts.append("iou_refine")
                    reasons.append("Tightened stride_x=1 and relaxed core edges slightly for higher IoU.")

            if report.overall_fps < 27.0:
                g.stride_x = 2
                g.stride_y = 2
                tag_parts.append("fps_fast")
                reasons.append("Increased stride to boost OpenMV FPS.")

            if not reasons:
                g.core_a_min = max(18, g.core_a_min - 1)
                g.merge_margin = 12
                tag_parts.append("polish")
                reasons.append("Fine-tuning LAB margins and blob merge radius toward optimal targets.")

        tag = "_".join(tag_parts)[:32] or f"mut{gen_idx}"
        rationale = " ".join(reasons)
        return tag, rationale

    def synthesize(
        self,
        gen_idx: int,
        current_code: str,
        report: EvaluationReport,
        history: List[dict],
    ) -> SynthesisResult:
        if self.backend in ("auto", "llm"):
            try:
                llm_code = _try_llm_synthesis(current_code, report, history)
                if llm_code:
                    ok, issues = validate_micropython_candidate(llm_code)
                    if ok:
                        return SynthesisResult(
                            code=llm_code,
                            tag=f"llm_g{gen_idx}",
                            rationale="Synthesized by external LLM backend from EvaluationReport.",
                            backend_used="llm",
                            validation_warnings=issues,
                        )
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError):
                if self.backend == "llm":
                    raise

        tag, rationale = self._mutate_genome_from_report(gen_idx, report)
        code = _render_micropython_from_genome(self._genome, rotate_cw=self.rotate_cw)
        ok, issues = validate_micropython_candidate(code)
        if not ok:
            raise RuntimeError(f"Generated candidate failed validation: {issues}")

        return SynthesisResult(
            code=code,
            tag=tag,
            rationale=rationale,
            backend_used="heuristic",
            validation_warnings=issues,
        )
