# Technical Specification: Step 0 — Camera Check and FOV Calibration

| Field | Value |
| :--- | :--- |
| Document | `docs/step0_fov_calibration.md` |
| Version | 1.0 |
| Date | 2026-11-16 |
| Scope | `openmv_firmware/fov_calib_script.py`, `evaluation/camera_fov_calibrator.py`, `evaluation/openmv_serial.py`, `evaluation/fov_config.py`, `sar_simulator/fiducials.py`, `config/fov_calibration.json` |
| Depends on | `docs/context.md` (§2 rotation, §5 `CALIB:` contract), `docs/hardware_environment.md` |

---

## 1. Purpose

Before generating SAR scenes, the system needs:

1. To confirm that the OpenMV Cam H7 Plus responds over USB and runs scripts **without the OpenMV IDE**.
2. To find the screen rectangle (**active area / ROI**) that falls fully inside the field of view of the 90°-rotated camera.
3. To confirm the correct rotation direction (`ROTATE_90_CW`).
4. To estimate the initial homography **H: screen → camera (240×320)**, which the evaluator (Step 2) uses to project the *Ground Truth* into camera space.

The result is persisted in `config/fov_calibration.json`, which the simulator (Step 1) and the evaluator (Step 2) consume.

---

## 2. Components

```mermaid
flowchart LR
    subgraph Host["Host PC (venv, Python 3.14)"]
        CAL["camera_fov_calibrator.py<br/>GUI cv2 + logic"]
        FID["fiducials.py<br/>36h11 markers and layout"]
        SER["openmv_serial.py<br/>raw REPL"]
        CFG["fov_config.py<br/>pydantic schema"]
        JSON[("config/fov_calibration.json")]
    end
    subgraph Cam["OpenMV Cam H7 Plus"]
        SCR["fov_calib_script.py<br/>find_apriltags TAG36H11"]
    end
    MON["Monitor 1366x768<br/>ROI + 4 AprilTags"]
    CAL --> FID --> MON
    MON -- "light" --> SCR
    CAL --> SER -- "USB CDC: script" --> SCR
    SCR -- "INFO: / CALIB: / FRAME:" --> SER --> CAL
    CAL --> CFG --> JSON
```

| Module | Responsibility |
| :--- | :--- |
| `openmv_firmware/fov_calib_script.py` | Camera-side script (MicroPython). Applies the 90° correction, detects tags 0–3 and emits telemetry. Also runs from the OpenMV IDE. |
| `evaluation/openmv_serial.py` | `OpenMVLink` class: port autodetection (VID 1209:ABD1), raw REPL, chunked script upload, line-by-line output streaming, interruption, script constant rewriting (`patch_constants`). Reused by the Step 2 runner. |
| `sar_simulator/fiducials.py` | Single source of truth for marker geometry: generation (`cv2.aruco.generateImageMarker`), layout inside the ROI, drawing with a quiet zone, OpenCV detection (mock). Shared with the simulator. |
| `evaluation/fov_config.py` | `FovCalibration` model (pydantic) with load/save of the JSON. |
| `evaluation/camera_fov_calibrator.py` | Interactive tool: camera thread (real or mock), fullscreen window, homography estimation, orientation check, auto-fit, save. |

---

## 3. Serial Communication Protocol

### 3.1 Transport (raw REPL)

1. `\r Ctrl-C Ctrl-C` → interrupts any running program (including `main.py`).
2. `Ctrl-A` → waits for `raw REPL; CTRL-B to exit\r\n>`.
3. Upload the code in 256-byte chunks, then `Ctrl-D` → the camera answers `OK`.
4. The script's stdout arrives as text lines. When it ends: `<stdout>\x04<stderr>\x04>`.
5. To stop: `Ctrl-C Ctrl-C`, `Ctrl-B`.

### 3.2 Messages emitted by `fov_calib_script.py`

| Prefix | Frequency | Content |
| :--- | :--- | :--- |
| `INFO:` | once at startup | `{"fw","board","sensor_id","width","height","rot_cw"}` |
| `CALIB:` | every frame | `{"width":240,"height":320,"fps":17.9,"rot_cw":true,"frame":N,"tags":{"0":[cx,cy],…},"corners":{"0":[[x,y]×4],…}}` |
| `FRAME:` | every `PREVIEW_EVERY` frames | Base64 grayscale JPEG of the processed frame (with overlay). |
| `PREVIEW_ERR:` | on failure | The preview is disabled and the script keeps running. |

The `tags` field follows exactly the contract in `docs/context.md` §5. `fps`, `corners`, `frame` and `rot_cw` are backwards-compatible extensions. When an ID appears more than once, only the largest detection is reported.

### 3.3 Parameters rewritten by the host

`ROTATE_90_CW`, `PREVIEW_EVERY`, `PREVIEW_QUALITY` (via `patch_constants`, which replaces the top-level `NAME = value` line before upload).

---

## 4. Marker Geometry (`fiducials.py`)

* Family: `DICT_APRILTAG_36h11` (OpenCV) ≡ `image.TAG36H11` (OpenMV). IDs 0–3.
* Layout in the ROI: **ID 0 top-left, ID 1 top-right, ID 2 bottom-right, ID 3 bottom-left**.
* Marker side: `tag_px = max(48, tag_frac · min(roi_w, roi_h))`, rounded down to a multiple of 8 (8 cells: 6 data + 2 border) for crisp cells. Default `tag_frac = 0.22`.
* Quiet zone (`margin_px = max(6, tag_px // 6)`) painted white between the ROI edge and the marker.

---

## 5. Algorithms

### 5.1 Visibility (green/red)

* After each ROI, marker size or rotation change, detections are ignored for `SETTLE_S = 0.6 s` (pipeline latency: screen → camera → USB).
* A marker is **green** if it was detected at least once during the last `1.0 s` of valid detections, **red** if not, and **yellow** while there is no valid data yet.

### 5.2 Homography estimation (screen → camera)

1. The last 15 valid frames are taken; for each ID, the **median** of its camera centers.
2. If all 4 IDs are present, an initial `H0` is computed with `cv2.getPerspectiveTransform` (exact 4-point solution).
3. The 4 corners of each detection are matched to the 4 screen corners of the marker **by proximity to the `H0` projection** (independent of the corner order returned by the firmware). Without `H0`, they are matched by angle around the center.
4. `cv2.findHomography` (least squares, method 0) over centers + corners (up to 20 points per frame).
5. The **RMS reprojection error** in camera pixels is reported.

`homography_roi_to_cam = H_screen_to_cam · T(roi_x, roi_y)` is also saved, for scenes rendered in coordinates relative to the ROI.

### 5.3 Orientation check

The Jacobian of `H` is evaluated at the ROI center:

* Negative determinant → **mirror image** (wrong hmirror/vflip setup).
* Screen `+x` axis → camera `+x` → **OK**.
* Screen `+x` axis → camera `−x` → **inverted 180°** → press `R` (or `--auto` switches it).
* Screen `+x` axis → camera ±`y` → transposition problem / mount different from 90°.

### 5.4 Auto-fit (key `A`)

Finds the largest axis-aligned screen rectangle whose 4 corners, projected with `H`, lie inside `[m, 240−m] × [m, 320−m]` (`m = --margin`, 10 px by default) and inside the screen. Greedy algorithm: it starts from a seed around the inverse projection of the camera center and grows each side in steps of 64→1 px while the constraint holds. Since the projection of a rectangle is convex, checking the 4 corners is enough.

> [!WARNING]
> Auto-fit extrapolates `H` beyond the observed area and ignores lens distortion. That is why `--auto` runs **two passes** (fit → re-measure → fit) and checks that all 4 markers are visible before saving.

### 5.5 `--auto` mode (state machine)

| Phase | Action | Transition |
| :--- | :--- | :--- |
| 0 | Wait for camera data (≥ 2 tags). If the orientation is inverted 180°, switch the rotation and restart. | Auto-fit OK → 1. Timeout 40 s → exit code 2. |
| 1 | Wait for 4 visible tags for 2 s and refine with a second auto-fit. | → 2. Without stability for 12 s: shrink the ROI 10%. |
| 2 | Wait for 4 visible tags for 2 s. | → 3. |
| 3 | Stable measurement and save. | Exit 0 (4/4) or 1 (incomplete). |

---

## 6. Output File: `config/fov_calibration.json`

| Field | Type | Description |
| :--- | :--- | :--- |
| `version`, `created_at`, `mock`, `firmware` | meta | Traceability. |
| `screen_w`, `screen_h` | int | Screen resolution during calibration (the simulator must use the same one, in fullscreen). |
| `roi_x`, `roi_y`, `roi_w`, `roi_h` | int | Active area in screen pixels. |
| `rotate_cw` | bool | Confirmed rotation (`True` = transpose + hmirror). |
| `sensor` | obj | `transpose`, `hmirror`, `vflip`, `framesize` to reproduce in firmware. |
| `camera_w`, `camera_h` | int | 240, 320. |
| `tag_family`, `tag_ids`, `tag_frac`, `tag_size_px`, `tag_margin_px` | | Marker geometry. |
| `tag_screen_centers` | {id: [x,y]} | Marker centers on screen. |
| `tag_camera_centers` | {id: [x,y]} \| null | Median centers detected by the camera. |
| `all_tags_visible`, `orientation_ok` | bool | Calibration validity. |
| `homography_screen_to_cam` | 3×3 \| null | H screen → camera (normalized, `h33 = 1`). |
| `homography_roi_to_cam` | 3×3 \| null | H ROI-relative → camera. |
| `reprojection_rms_px` | float | Fit quality (camera px). |
| `camera_fps` | float | FPS measured by the calibration script. |
| `notes` | str | Warnings (e.g. incomplete save). |

When saving, a copy of the last camera frame is also written to `config/fov_calibration_camera.png`.

---

## 7. Usage

> [!IMPORTANT]
> Close the OpenMV IDE first (it holds `/dev/ttyACM0` in exclusive mode).

```bash
# Interactive with the real camera (recommended for fine framing)
venv/bin/python evaluation/camera_fov_calibrator.py

# Automatic: detect, fix the rotation, auto-fit x2, save and exit
venv/bin/python evaluation/camera_fov_calibrator.py --auto

# Without hardware (virtual camera with a known homography)
venv/bin/python evaluation/camera_fov_calibrator.py --mock
venv/bin/python evaluation/camera_fov_calibrator.py --mock --headless --auto --output scratch/fov_mock.json
```

| Key | Action |
| :--- | :--- |
| Arrows | Move the ROI center (step 2/10/40 px, `TAB` cycles) |
| `+` / `-` | Scale width and height together (±4%) |
| `1` / `2`, `3` / `4` | Width only / height only |
| `5` / `6` | Shrink / grow the markers |
| `A` | Auto-fit to the FOV |
| `R` | Switch rotation 90° CW ↔ CCW (restarts the camera script) |
| `G` | Restart the camera script (re-runs auto-exposure before locking gain/WB) |
| `C` | Center the ROI · `P` preview · `F` fullscreen |
| `S` | Save `config/fov_calibration.json` |
| `Q` / `Esc` | Quit |

Relevant options: `--port`, `--screen WxH`, `--rotate cw|ccw`, `--tag-frac`, `--margin`, `--preview-every`, `--reset` (ignore the previous calibration), `--max-seconds`.

The calibrator **resumes the previous calibration** (ROI, marker size, rotation) if the JSON exists and the screen resolution matches.

---

## 8. Validation

| Test | Result |
| :--- | :--- |
| Raw REPL execution on the real camera (fw 4.0.1) | OK: `INFO` + `CALIB` at ~18 FPS + `FRAME` previews (~3.8 KB). |
| Mock, headless `--auto`, initial rotation correct | OK: 4/4 markers, RMS 0.47 px, estimated H matches the simulated one (screen corner (0,0) → (−70.5, 91.6) vs. ground truth (−70, 92)). |
| Mock, headless `--auto`, initial rotation inverted (`--rotate ccw`) | OK: inversion detected, automatic switch to CW, 4/4 markers, RMS 0.45 px. |
| Real camera, `--auto` | **PASSED**: automatically detected 180° inversion (`CW -> CCW`), auto-fitted twice to `ROI x=264 y=0 w=721 h=740`, `4/4` markers visible, `orientation_ok = true`, RMS `2.055 px` over 244 points, saved to `config/fov_calibration.json` + `config/fov_calibration_camera.png`. |

---

## 9. Known Limitations

* Auto-exposure and white balance lock 1.5 s after the script starts: the calibration window must already be on screen (the calibrator shows it before starting the camera). If the image looks too dark or bright, press `G`.
* The on-screen camera preview may fall within the camera's FOV; at that size the markers it contains are not decodable, so it causes no false detections.
* The homography is a planar model; it does not model radial lens distortion.
