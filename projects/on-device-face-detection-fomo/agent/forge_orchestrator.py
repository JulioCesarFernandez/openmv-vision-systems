#!/usr/bin/env python3
"""Autonomous closed-loop Hardware-in-the-Loop forge orchestrator (Step 3).

Runs the evolutionary synthesis loop:
  1. Evaluates Generation 0 (``openmv_firmware/base_template.py``) across the
     5 progressive SAR degradation levels (on real OpenMV USB or ``--mock``).
  2. Iteratively calls ``LLMSynthesizer`` to generate improved MicroPython
     candidates into ``openmv_firmware/candidates/``.
  3. Evaluates each candidate, tracks the best-performing algorithm by
     ``fitness_score`` (and promotion gates), and writes the winning standalone
     firmware to ``openmv_firmware/deployed_main.py``.

Usage
-----
  venv/bin/python agent/forge_orchestrator.py --mock --max-iters 5 --frames 50
  venv/bin/python agent/forge_orchestrator.py --max-iters 4 --frames 45
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm_synthesizer import LLMSynthesizer  # noqa: E402
from evaluation.fov_config import DEFAULT_FOV_PATH, FovCalibration  # noqa: E402
from evaluation.metrics import EvaluationReport  # noqa: E402
from evaluation.openmv_runner import DEFAULT_LOG_DIR, evaluate_candidate, print_report  # noqa: E402
from evaluation.openmv_serial import patch_constants  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_TEMPLATE = PROJECT_ROOT / "openmv_firmware" / "base_template.py"
CANDIDATES_DIR = PROJECT_ROOT / "openmv_firmware" / "candidates"
DEPLOYED_MAIN = PROJECT_ROOT / "openmv_firmware" / "deployed_main.py"


def _is_better(new: EvaluationReport, best: EvaluationReport) -> bool:
    if new.meets_minimum_targets != best.meets_minimum_targets:
        return new.meets_minimum_targets
    return new.fitness_score > best.fitness_score


def run_forge(
    calib_path: Path = DEFAULT_FOV_PATH,
    levels: List[int] = [1, 2, 3, 4, 5],
    frames_per_level: int = 50,
    max_iters: int = 5,
    mock: bool = False,
    port: str | None = None,
    backend: str = "auto",
    seed: int = 42,
    stop_on_min: bool = False,
) -> int:
    calib = FovCalibration.load(calib_path)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    synth = LLMSynthesizer(backend=backend, rotate_cw=calib.rotate_cw)
    history: List[dict] = []

    print(f"[forge] Starting autonomous synthesis | mode={'MOCK' if mock else 'USB-HIL'} | "
          f"levels={levels} | frames/lvl={frames_per_level} | rotate_cw={calib.rotate_cw}", flush=True)

    # Generation 0: baseline template
    best_path = BASE_TEMPLATE
    best_code = BASE_TEMPLATE.read_text()
    best_report = evaluate_candidate(
        best_path, calib_path=calib_path, levels=levels,
        frames_per_level=frames_per_level, mock=mock, port=port, seed=seed,
    )
    print(f"\n[forge] Generation 0 (baseline): {best_path.name}")
    print_report(best_report)

    history.append({
        "gen": 0,
        "tag": "baseline",
        "path": str(best_path),
        "fitness": best_report.fitness_score,
        "recall": best_report.overall_recall,
        "iou": best_report.overall_iou,
        "err": best_report.overall_centroid_err_px,
        "fpr": best_report.overall_fpr,
        "fps": best_report.overall_fps,
        "meets_min": best_report.meets_minimum_targets,
        "meets_opt": best_report.meets_optimal_targets,
    })

    current_code = best_code
    current_report = best_report

    for gen in range(1, max_iters + 1):
        if current_report.meets_optimal_targets:
            print("[forge] Optimal targets already achieved; stopping early.")
            break
        if stop_on_min and current_report.meets_minimum_targets:
            print("[forge] Minimum promotion targets achieved (--stop-on-min); stopping early.")
            break

        syn = synth.synthesize(gen, current_code, current_report, history)
        cand_path = CANDIDATES_DIR / f"gen_{gen:02d}_{syn.tag}.py"
        cand_path.write_text(syn.code)
        print(f"[forge] Generation {gen} ({syn.backend_used}:{syn.tag}) -> {cand_path.name}")
        print(f"[forge] Rationale: {syn.rationale}", flush=True)
        if syn.validation_warnings:
            print(f"[forge] Static validator warnings: {syn.validation_warnings}", flush=True)

        rep = evaluate_candidate(
            cand_path, calib_path=calib_path, levels=levels,
            frames_per_level=frames_per_level, mock=mock, port=port, seed=seed,
        )
        print_report(rep)

        history.append({
            "gen": gen,
            "tag": syn.tag,
            "backend": syn.backend_used,
            "rationale": syn.rationale,
            "path": str(cand_path),
            "fitness": rep.fitness_score,
            "recall": rep.overall_recall,
            "iou": rep.overall_iou,
            "err": rep.overall_centroid_err_px,
            "fpr": rep.overall_fpr,
            "fps": rep.overall_fps,
            "meets_min": rep.meets_minimum_targets,
            "meets_opt": rep.meets_optimal_targets,
        })

        current_code = syn.code
        current_report = rep
        if _is_better(rep, best_report):
            best_report = rep
            best_code = syn.code
            best_path = cand_path
            print(f"[forge] New champion: {cand_path.name} (fitness={rep.fitness_score:.2f}, min={rep.meets_minimum_targets})")

    # Promote champion to openmv_firmware/deployed_main.py with bench orientation baked in
    promoted = patch_constants(best_code, ROTATE_90_CW=calib.rotate_cw)
    DEPLOYED_MAIN.write_text(promoted)
    print(f"\n[forge] PROMOTED {best_path.name} -> {DEPLOYED_MAIN.relative_to(PROJECT_ROOT)}")
    print(f"[forge] Final Champion: fitness={best_report.fitness_score:.2f} | "
          f"Recall={best_report.overall_recall*100:.1f}% | IoU={best_report.overall_iou:.3f} | "
          f"Err={best_report.overall_centroid_err_px:.2f}px | FPR={best_report.overall_fpr*100:.1f}% | "
          f"FPS={best_report.overall_fps:.1f} | MEETS_MIN={best_report.meets_minimum_targets}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = DEFAULT_LOG_DIR / f"forge_summary_{'mock' if mock else 'usb'}_{ts}.json"
    summary_path.write_text(json.dumps({
        "mock": mock,
        "levels": levels,
        "frames_per_level": frames_per_level,
        "champion_source": str(best_path),
        "deployed_main": str(DEPLOYED_MAIN),
        "best_report": best_report.model_dump(),
        "history": history,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"[forge] Summary written to {summary_path.relative_to(PROJECT_ROOT)}")
    return 0 if best_report.meets_minimum_targets else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(DEFAULT_FOV_PATH))
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--frames", type=int, default=50, help="frames per level")
    ap.add_argument("--max-iters", type=int, default=5)
    ap.add_argument("--mock", action="store_true", help="run offline using virtual OpenMV shim")
    ap.add_argument("--port", default=None)
    ap.add_argument("--backend", choices=["auto", "llm", "heuristic"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stop-on-min", action="store_true")
    args = ap.parse_args()
    return run_forge(
        calib_path=Path(args.calib),
        levels=args.levels,
        frames_per_level=args.frames,
        max_iters=args.max_iters,
        mock=args.mock,
        port=args.port,
        backend=args.backend,
        seed=args.seed,
        stop_on_min=args.stop_on_min,
    )


if __name__ == "__main__":
    sys.exit(main())
