# Mutation Prompt Template

Given the current candidate MicroPython script, its 5-level `EvaluationReport`, and the prioritized `failure_diagnosis`, synthesize an improved candidate script that fixes the observed failure modes without degrading passing metrics.

## Diagnostic Playbook
- **High FPR (> 3%) on target-absent / 100%-smoke frames:**
  - Eliminate unconditional IIR `img.blend(temporal_fb, ...)` smearing, which leaves orange ghosts for 1-3 frames after the target disappears.
  - Add multi-frame track confirmation or core-chroma verification (`img.get_statistics(roi=...)` or strict inner-core LAB pass) and reject low-density / extreme-aspect-ratio distractors.
- **Low Recall in Level 2 / Level 5 (smoke & fog):**
  - Dense translucent smoke compresses CIE `a*` and `b*` toward 0 and raises `L*`.
  - Estimate frame brightness/contrast or use dual-tier LAB thresholds (a strict core threshold + a smoke-tolerant threshold gated by spatial proximity to the tracked position or confirmed by compactness/area).
- **Low IoU in Level 4 (branch occlusion) or Level 3 (blur):**
  - Use `merge=True` with tuned `margin` (e.g. `margin=10..14`) or merge nearby candidate blobs belonging to the same object, and compensate mild erosion/dilation without bloating bounding boxes.
- **Low FPS (< 25 FPS):**
  - Avoid full-frame `histeq()`, `median()`, or `gaussian()` on every frame; use fast `x_stride=2, y_stride=1` in `find_blobs`, ROI-restricted verification (`roi=...` around predicted track), and lightweight arithmetic.

Return ONLY valid Python/MicroPython code.
