# Development Log — SAR-EDGE-FORGE

| Field | Value |
| :--- | :--- |
| Document | `docs/development_log.md` |
| Type | Chronological engineering log (append-only) |
| Owner | Development agent (senior embedded systems / computer vision engineer) |
| Related documents | `docs/objectives.md`, `docs/context.md`, `docs/AGENTS.md`, `docs/hardware_environment.md`, `docs/step0_fov_calibration.md` |

Records **what** was done, **why** (decisions) and **what is pending**, so any agent or person can resume the work without reconstructing the history.

---

## 1. Overall Implementation Plan

| Step | Deliverable | Status |
| :--- | :--- | :--- |
| 0 | Camera check + interactive FOV calibrator (`openmv_firmware/fov_calib_script.py`, `evaluation/camera_fov_calibrator.py`) | **Completed and validated in mock + on real hardware (`config/fov_calibration.json` saved: 4/4 tags, `rotate_cw=false`, RMS 2.055 px)** |
| 1 | SAR simulator + Ground Truth inside the calibrated ROI (`sar_simulator/env_generator.py`), 5 levels | **Completed and benchmarked (>33 FPS on Level 5, >248 FPS on Level 1/4)** |
| 2 | USB runner + homography-based metrics (`evaluation/openmv_runner.py`, `evaluation/metrics.py`, `evaluation/mock_openmv.py`), `--mock` mode | **Completed and validated both in `--mock` and real USB-HIL** |
| 3 | Agentic orchestrator (`agent/prompts/`, `agent/llm_synthesizer.py`, `agent/forge_orchestrator.py`) and promotion to `deployed_main.py` | **Completed; real USB-HIL champion promoted with `MEETS_MIN=True` (`Fitness=94.72`)** |

```mermaid
flowchart LR
    S0["Step 0<br/>FOV calibration"] --> J[("fov_calibration.json")]
    J --> S1["Step 1<br/>SAR simulator + GT"]
    J --> S2["Step 2<br/>runner + metrics"]
    S1 --> S2
    S2 --> S3["Step 3<br/>agentic orchestrator"]
    S3 --> D["deployed_main.py<br/>standalone"]
```

---

## 2. Session 2026-11-16

### 2.1 Mandatory reading

`docs/objectives.md`, `docs/context.md`, `docs/AGENTS.md` and `openmv_firmware/base_template.py` were read in full. Key requirements carried forward:

* Fitness: Recall ≥ 85%, IoU ≥ 0.60, centroid error ≤ 10 px, FPR ≤ 3%, ≥ 25 FPS, 0 `MemoryError` over 10,000 frames.
* 5-level curriculum (nominal, smoke/fog, blur/noise, occlusion/distractors, combined stress).
* Camera rotated 90° → `set_transpose(True)` + `hmirror` (CW) / `vflip` (CCW) → 240×320 canvas.
* `CALIB:` and `TELEMETRY:` contracts (`docs/context.md` §5).
* Path sandbox: everything inside `./` (scratch files go to `./scratch/`).

### 2.2 Environment discovery

Details in `docs/hardware_environment.md`. Summary:

1. Camera detected at `/dev/ttyACM0` (VID:PID 1209:ABD1). User in `dialout`.
2. **Port busy** (`EBUSY`): read-only diagnostics through `/proc/*/fd` showed the **OpenMV IDE** held it. The user closed it.
3. REPL probe: **firmware v4.0.1**, MicroPython 1.15, board OPENMV4P; **raw REPL working** → scripts can be run without the IDE.
4. Monitor 1366×768, X11, OpenCV 5.0 with Qt backend, `cv2.aruco` with `DICT_APRILTAG_36h11`.
5. Existing defect: `base_template.py` and `deployed_main.py` are syntactically invalid (indentation lost, Markdown fences inside the code).

### 2.3 Step 0 design decisions

| # | Decision | Rationale |
| :--- | :--- | :--- |
| D1 | Run scripts through the **MicroPython raw REPL** (`evaluation/openmv_serial.py`) instead of the OpenMV IDE debug protocol. | Standard and robust, no extra dependencies (only pyserial), reusable in Step 2. Verified on fw 4.0.1. |
| D2 | Calibration script in **GRAYSCALE**. | AprilTags only use luminance; lower cost and higher FPS (~18 FPS with preview). |
| D3 | Extend `CALIB:` with `fps`, `corners`, `frame`, `rot_cw` (keeping `tags` intact). | Corners allow a robust homography (up to 20 points instead of 4); `fps` is required by the task. |
| D4 | Base64 JPEG preview (`FRAME:`) at a configurable rate. | Lets the user see what the camera sees without the IDE, at a bounded USB cost (~5 KB/frame). |
| D5 | Marker geometry in a shared module (`sar_simulator/fiducials.py`). | The simulator and the calibrator must draw identical markers so the homography stays valid. |
| D6 | Configuration schema with **pydantic** (`evaluation/fov_config.py`). | Validation on load in Steps 1–2; explicit contract for the JSON. |
| D7 | Orientation check through the **sign of the homography Jacobian**. | CW and CCW differ by 180°; the Jacobian tells upright / inverted / mirrored / rotated apart without heuristics on IDs. |
| D8 | **Auto-fit** (greedy maximization of the rectangle inside the inverse projection of the frame). | Speeds up framing; the user fine-tunes by keyboard. |
| D9 | **`--mock` camera** that projects the canvas with a known homography and detects with `cv2.aruco`. | Validates the whole pipeline without hardware and allows regression tests (`--headless`). |
| D10 | 0.6 s *settle* window after each change. | Avoids mixing detections of the old layout with the new one (screen → camera → USB latency). |
| D11 | Show the window **before** starting the camera script. | The script locks gain/WB 1.5 s after starting; it has to see the calibration scene. |

### 2.4 Files created

| File | Contents |
| :--- | :--- |
| `openmv_firmware/fov_calib_script.py` | Camera-side calibration script (MicroPython). |
| `evaluation/openmv_serial.py` | `OpenMVLink`: autodetection, raw REPL, streaming, `patch_constants`. |
| `evaluation/fov_config.py` | `FovCalibration` model + load/save of `config/fov_calibration.json`. |
| `sar_simulator/fiducials.py` | 36h11 marker generation, ROI layout, drawing, OpenCV detection. |
| `evaluation/camera_fov_calibrator.py` | Interactive / automatic / mock calibrator. |
| `docs/hardware_environment.md`, `docs/step0_fov_calibration.md`, `docs/development_log.md` | Formal documentation. |
| `scratch/*` | Probe scripts and diagnostic captures (not part of the product). |

### 2.5 Validation performed

| Test | Result |
| :--- | :--- |
| `scratch/probe_repl.py` (REPL + raw REPL) | OK |
| `scratch/test_calib_run.py`: calibration script on real camera, 8 s | OK: 99 `CALIB` lines, 33 `FRAME`, ~18 FPS. Without markers on screen → `tags:{}` (expected). |
| `scratch/grab_frame.py`: capture of the real view | Monitor seen in landscape in the lower half of the frame (`scratch/cam_view.png`). |
| Calibrator `--mock --headless --auto` | OK: 4/4, RMS 0.47 px, H recovered. |
| Calibrator `--mock --headless --auto --rotate ccw` | OK: 180° inversion detected and fixed automatically. |
| Calibrator `--auto` on **real camera** (after fixing quiet-zone border & HUD placement) | **PASSED**: flipped `CW -> CCW`, auto-fit `ROI x=264 y=0 w=721 h=740`, `4/4` markers, `orientation_ok=true`, RMS `2.055 px`, saved `config/fov_calibration.json`. |

### 2.6 Resolution of initial real-camera detection failure

* **Root causes found** via `--dump-preview`:
  1. The status border (`GREEN`/`RED`) was drawn at `pad = q // 2`, cutting the white quiet zone in half and appearing as a dark outer rectangle in grayscale (`RED` has low luminance), breaking AprilTag quad segmentation. Fixed by drawing the border outside the quiet zone (`pad = q + thick // 2`).
  2. When the sidebar width was slightly narrower than `hud_w = 330`, the HUD fell back to the ROI center and overlapped the inner corners of the markers' quiet zones. Fixed by shrinking `hud_w` to fit sidebars (`>= 230 px`) and clamping any inner HUD strictly inside the marker-free center box.
  3. With fewer than 4 tags visible, corner matching previously assumed an upright orientation; replaced with a 2D similarity (Procrustes) predictor from tag centers (`similarity_predictor`) so even 180°-inverted orientations compute a valid homography and trigger automatic rotation correction.

---

## 3. Steps 1–3 Summary & Final Validation

1. **Step 1 (`sar_simulator/env_generator.py`):** 5-level SAR scene generator using `config/fov_calibration.json` + AprilTag layout (`quiet_val=175` to prevent OV5640 auto-exposure crushing), deterministic target-absent and 100%-smoke blackout frames for FPR, `cv2.randn` + half-res smoke blending (>33 FPS even on Level 5).
2. **Step 2 (`evaluation/metrics.py`, `evaluation/mock_openmv.py`, `evaluation/openmv_runner.py`):**
   - Homography projection of GT polygons/centroids into `240x320` camera coords, IoU, centroid error, Recall, FPR, FPS, and composite Fitness score.
   - `mock_openmv.py` faithfully emulates OpenMV v4.0.1 (`sensor.width()` staying 320 after transpose, `OSError: Images not equal!`, loop `alloc_extra_fb` `MemoryError`, CIE LAB `find_blobs`, exact snapshot-to-telemetry pairing).
   - Real USB-HIL runner measures and compensates **75.5 ms** display-to-USB latency and patches `ROTATE_90_CW` + `SEARCH_ROI` during bench tests.
3. **Step 3 (`agent/prompts/`, `agent/llm_synthesizer.py`, `agent/forge_orchestrator.py`):**
   - Static MicroPython AST/safety validator + external LLM backend (OpenAI/Anthropic via HTTPS) + diagnostic evolutionary synthesizer (`_Genome` -> dual/multi-tier LAB + kinematic gating + 1-frame SDRAM `temporal_fb` bridge).
   - **Real USB-HIL 5-level forge result (`gen_02_fpr_tight.py` promoted to `openmv_firmware/deployed_main.py`):**
     - Overall Recall **85.5%**, Mean IoU **0.683**, Centroid Error **2.84 px**, FPR **2.8%**, Speed **55.5 FPS**, `MemoryError` **0**, **Fitness = 94.72**, **`MEETS_MIN = True`**.
   - **`--mock` validation on `openmv_firmware/deployed_main.py`:**
     - Overall Recall **100.0%**, Mean IoU **0.852**, Centroid Error **1.12 px**, FPR **2.3%**, Speed **31.4 FPS**, `MemoryError` **0**, **Fitness = 100.57**, **`MEETS_MIN = True`**.

---

## 4. Session 2026-11-17 — Decoupled Calibration & Physical Guided Validation

1. **Schemas (`evaluation/fov_config.py`, `evaluation/metrics.py`, `evaluation/openmv_runner.py`):** Added `CameraIntrinsics` (`config/camera_intrinsics.json`), `FloorExtrinsics` (`config/floor_extrinsics.json`), and optional `x_cm`, `y_cm` fields on `TelemetryRecord`.
2. **Firmware Script (`openmv_firmware/fov_calib_script.py`):** Added optional `ROTATE_MODE` (`"cw"`, `"ccw"`, `"none"`), `USE_RGB565`, and `FIND_TAGS` toggles while keeping Step 0 defaults 100% intact.
3. **Intrinsics (`evaluation/intrinsics_calibrator.py`):** Printable chessboard generator, USB JPEG capture + `cv2.calibrateCamera`, and `--mock` validation (12/12 views, RMS `0.1481 px`, recovered `fx=295.2` vs `295.0`).
4. **Extrinsics (`evaluation/extrinsics_calibrator.py`):** 4-AprilTag floor calibration (`H_pix_to_cm`, `H_cm_to_pix`, `floor_poly_px`, `solvePnP` height/tilt), printable floor tags generator, auto-invocation of `firmware_builder.py`, and `--mock` verification (4/4 tags, RMS `0.0000 cm`, height `119.1 cm`, tilt `12.17 deg`).
5. **Modular 3-Section Builder (`agent/firmware_builder.py`):** Assembles `# [SECTION: INTRINSICS]`, `# [SECTION: EXTRINSICS]` (`pixel_to_cm`), and `# [SECTION: VISION_CORE]` into `openmv_firmware/deployed_main.py` and validates with AST/MicroPython checks + `--mock` 5-level regression (`Fitness=100.57`, `MEETS_MIN=True`).
6. **Guided Physical Placement GUI (`evaluation/physical_guided_gui.py`):** 2-substate HITL interface (Sub-state A JPEG visual guide + audio cue + 1 red target & $N$ black adversarial distractor boxes + near→far range probing + green detectability / red non-detectability zones + illumination/background diagnosis; Sub-state B fast 100-frame `TELEMETRY:` evaluation with distractor FPR penalty). Validated offline with `--mock --headless --auto --rounds 6` progressing cleanly from tier 0 to tier 4.
7. **Zero-Print Calibration Update (2026-11-17):** Updated specification (`docs/context.md`, `docs/hardware_environment.md`) so **no paper printing is needed**:
   - Intrinsics displayed fullscreen directly on the `345 × 195 mm` laptop monitor (`1366 × 768 px`, exact mm-calibrated chessboard squares).
   - Extrinsics calibrated using a **single `TAG36H11` marker on a smartphone on the floor** (`72 mm` white square, `64 mm` black tag square), moved sequentially across multiple guided floor waypoints.
8. **Real Hardware Calibration & Physical Floor Session (`2026-11-17`):**
   - `config/camera_intrinsics.json`: 12/12 views on laptop screen (`345×195 mm`), `fx=339.15, fy=342.15, cx=117.59, cy=176.27`, RMS `1.4998 px`.
   - `config/floor_extrinsics.json`: 5/5 mobile floor placements, `height=49.77 cm`, `tilt=53.65°`, `floor=16.38×25.85 cm`, RMS `0.0000 cm`; auto-rebuilt `openmv_firmware/deployed_main.py`.
   - Low-light exposure/filter benchmark on OV5640 (`v4.0.1`): auto-exposure capped at `exp_us=101244, gain=23.8 dB` (`L_mean=10.0, a_max=+8` in dim room); `set_gainceiling(64)` corrupts AEC in v4.0.1 (removed); added `LOW_LIGHT_BOOST` (`set_auto_exposure(False, exposure_us=...)` up to `240 ms`), selectable `IMAGE_FILTER` (`none/clahe/mean/gaussian/temporal`), and dynamic object-size box adaptation in `physical_guided_gui.py`.
   - Real USB physical session (`evaluation/logs/physical_eval_usb_20261117_163813.json`): **Rounds 1–4 (`tier 0..3`) all achieved `100.0% Recall`, `0.0% FPR` (`0` distractor hits), centroid error `2.42–3.93 px`**, peak `IoU=0.656` at `tier 2`, `~14.7 FPS` (exposure-limited in dim room).
7. **Interactive SAR + Obstacle 2D Metric Floor Radar (`evaluation/sar_floor_radar.py`)**:
   - Implemented 3-section live radar firmware (`build_radar_firmware()`) with dual obstacle detection modes (`scene` multi-channel contrast thresholds vs `bg_diff` SDRAM `work_fb.difference(bg_fb)` after pressing `B`), SAR overlap exclusion (`_overlaps_sar`), footpoint metric projection `pixel_to_cm(ocx, ocy)` + width-derived metric radius `r_cm`, and extended `TELEMETRY:` JSON with `"obstacles"`.
   - Built synchronized dual-panel OpenCV Qt5 UI (left: 2× camera view with SAR & `OBS#` overlays; right: camera-aligned top-down 2D metric radar in cm with 5/10 cm grid, SAR trajectory trail, clickable `ORIGIN` waypoint, obstacle footprints, minimum clearance, and `PATH CLEAR` / `PATH BLOCKED!` corridor check). Caught and fixed OpenCV 5.0 Qt `cv2.error` (`NULL guiReceiver`) when closing window via the X button.
   - Extended `evaluation/mock_openmv.py` (`MockImage.difference()`, `compressed()`, `to_jpeg()`, and `ubinascii` import hook) so `sar_floor_radar.py` runs identically offline via `--mock`.
   - Verified with `py_compile`, `--mock --headless --max-seconds 3` (`pos=(8.08,8.19)cm, obstacles=1, fps=31.50`), `--headless --max-seconds 5` on real `/dev/ttyACM0` (`pos=(13.18,20.09)cm, fps=14.33`), and ~4.5 min interactive live session on X11.
8. **Standalone Studio, Reusable Calibration Profiles & Hybrid Agentic Physical HIL (`2026-11-17`)**:
   - Investigated agentic AI necessity in `evaluation/physical_guided_gui.py`: concluded geometric calibration and Sub-state A/B metric scoring must stay 100% deterministic, while closed-loop failure recovery (`--agentic` or key `A`) benefits from Agentic AI (`AgenticPhysicalTuner` combining `LLMSynthesizer` + empirical LAB box percentiles + AST validation + 3-section `firmware_builder` + safe hill-climb promotion).
   - Added `evaluation/calibration_manager.py` storing named reusable profiles in `config/profiles/{intrinsics,extrinsics}/` with `config/calibration_registry.json`, optional intrinsics clearing/skipping, and auto-rebuild of `openmv_firmware/deployed_main.py` on profile activation.
   - Created `sar_edge_studio.py` standalone desktop application integrating profile management (save/reuse/delete/clear), optional `intrinsics_calibrator.py`, `extrinsics_calibrator.py`, `physical_guided_gui.py` (with `--agentic` toggle), and `sar_floor_radar.py`.
   - Verified `py_compile`, `sar_edge_studio.py --smoke-test`, `physical_guided_gui.py --mock --headless --auto --rounds 3 --agentic --no-promote` (`100.0% Recall, 0.0% FPR, Fitness=104.00`), and `AgenticPhysicalTuner.tune_candidate()` failure recovery path (`fpr_tight_merge_up_fps_fast`).
