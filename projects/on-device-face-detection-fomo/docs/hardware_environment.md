# Verified Environment and Hardware Record

| Field | Value |
| :--- | :--- |
| Document | `docs/hardware_environment.md` |
| Status | Live (update on every hardware or software change) |
| Last verified | 2026-11-27 |
| Related documents | `docs/context.md`, `docs/objectives.md`, `docs/AGENTS.md`, `docs/step0_fov_calibration.md`, `docs/development_log.md` |

This document records the facts **measured empirically** on the test bench. It complements `docs/context.md`, which holds the theoretical specs. When the two disagree, the measured data in this document wins.

---

## 1. Host (PC)

| Item | Measured value | How it was verified |
| :--- | :--- | :--- |
| Operating system | Void Linux (runit, no systemd) | `docs/AGENTS.md` |
| C library | **glibc 2.41** | `ldd --version` |
| Graphical session | X11, `DISPLAY=:0.0` (no Wayland) | environment variables |
| Monitor resolution | **1366 × 768 @ 60 Hz** | `xrandr --current` |
| Physical laptop screen size | **345 mm × 195 mm** (`~0.253 mm/px`, used for zero-print intrinsics chessboard) | user measurement |
| Mobile phone floor marker | `TAG36H11` (ID `0`): **72 mm** white square outer background, **64 mm** black tag square | user measurement |
| Python | **3.14.4** | `venv/bin/python --version` |
| Virtual environment | **`./venv`** (not `./.venv`) | directory listing |
| OpenCV | 5.1.0.95 (`opencv-python`), HighGUI backend **Qt 5.15** (`cv2.CascadeClassifier` eliminado en OpenCV 5.x; `cv2.FaceDetectorYN` disponible) | `venv/bin/python` |
| `cv2.aruco` | Available; `DICT_APRILTAG_36h11` with 587 codes | direct check |
| NumPy | 2.5.5 | `pip list` |
| pyserial | 3.5 | `pip list` |
| pydantic | 2.14.4 | `pip list` |
| User groups | `cesar` belongs to `dialout` (serial port access without sudo) | `id` |

> [!IMPORTANT]
> `docs/AGENTS.md` says `./.venv`, but the project's real environment is `./venv` (explicit user instruction). All commands use `venv/bin/python`. **`pygame` is not used** (incompatible with Python 3.14): all rendering and fiducial generation goes through `cv2`.

---

## 2. Camera: OpenMV Cam H7 Plus

| Item | Measured value |
| :--- | :--- |
| Serial port | `/dev/ttyACM0` (stable symlink: `/dev/serial/by-id/usb-OpenMV_OpenMV_Virtual_Comm_Port_in_FS_Mode_376534743130-if00`) |
| USB VID:PID | `1209:ABD1` (“OpenMV Virtual Comm Port in FS Mode”) |
| Serial number | `376534743130` |
| OpenMV firmware | **v4.0.1** |
| MicroPython | 1.15.0 (build `e439f36`, 2021-05-27), HAL v1.9.0 |
| Board | `OPENMV4P-STM32H743` (`omv.board_type()` → `"H7"`) |
| Sensor | `sensor.get_id()` = **86 (0x56) → OV5640** |
| Free heap (MicroPython) at the REPL | ~215–238 KB (`gc.mem_free()`); framebuffers live in the 32 MB SDRAM |
| Internal flash storage | **32.66 MB free** (`32732 KB` total on `/`); files: `main.py`, `README.txt`, `ERROR.LOG`, `test_capture.jpg`, `.openmv_disk` |
| Built-in `tf` module | `tf.load(..., load_to_fb=True)`, `tf.classify`, `tf.segment`, `tf.free_from_fb`; ROM includes `person_detection` (`236 KB`, `96×96×1` uint8) |

### 2.1 Behaviour of the USB link

* The OpenMV IDE **keeps the port open in exclusive mode**. If it is open, any other access fails with `[Errno 16] Device or resource busy`. **Close the OpenMV IDE** (or disconnect it) before using the project tools.
* The firmware supports the standard **MicroPython raw REPL** (`Ctrl-C` interrupts, `Ctrl-A` raw mode, `Ctrl-D` runs, `Ctrl-B` goes back). This is the mechanism used to run scripts **without the IDE** (module `evaluation/openmv_serial.py`).
* Interrupting the camera with `Ctrl-C` stops the running `main.py`; it is not re-run until the next reset or power cycle.

### 2.2 Measured performance (calibration script)

| Setup | Measured FPS |
| :--- | :--- |
| `GRAYSCALE` + `QVGA` + `set_transpose(True)` + `find_apriltags(TAG36H11)` + base64 JPEG preview every 3 frames | **~18 FPS** sustained |
| `GRAYSCALE` + `QVGA (320×240)` + `ROTATE_MODE="none"` + `HaarCascade("frontalface", 25)` (`deployed_main.py`, `SCAN_SCALE=1.30`) | **24.79 FPS** sustained (max 25.50) |
| `GRAYSCALE` + `HQVGA (240×160)` + `ROTATE_MODE="none"` + `HaarCascade("frontalface", 25)` (`deployed_main.py`, `SCAN_SCALE=1.30`) | **45.03 FPS** sustained (max 46.91) |
| Preview JPEG (quality 35, 240×320 gray) | ~3.8 KB per image (~5 KB in base64) |

### 2.3 API compatibility in firmware v4.0.1

| API | Status / note |
| :--- | :--- |
| `sensor.set_transpose(True)` | Works; `img = sensor.snapshot()` becomes **240 × 320** (`img.width()=240`, `img.height()=320`). **Important quirks:** (1) `sensor.width()` and `sensor.height()` still return `320` and `240` in v4.0.1! Scripts must take `img.width()` / `img.height()` from `sensor.snapshot()` before calling `sensor.alloc_extra_fb(...)`. (2) In `GRAYSCALE` mode, toggling `set_transpose(True)` *after* taking a snapshot without `sensor.reset()` corrupts the image stride into horizontal stripes — always set orientation immediately after `sensor.reset()`. |
| `image.HaarCascade("frontalface", stages=25)` & `tf` | Both available on v4.0.1 (`frontalface`: 24×24, 25 stages, 2913 features; `tf` exposes `load`, `classify`, `segment`, `free_from_fb`). **Important fw v4.0.1 quirk:** `tf.segment()` triggers a hardware reset/hardfault in fw v4.0.1 even on minimal 1-op models, whereas `net.classify(img)` works reliably; FOMO models must flatten `[1, 12, 12, 2] -> [1, 1, 1, 288]` via `RESHAPE` and run through `net.classify(img)` (**21.72 FPS** measured for 16.9K-param `int8` FOMO, `35.9 KB`, `190.8 KB` free heap). |
| `img.find_apriltags(families=image.TAG36H11)` | Available. |
| `img.find_blobs(..., roi=None)` / `get_statistics(roi=None)` | **Throws `TypeError`** in v4.0.1 (`object 'NoneType' isn't a tuple or list`). Always pass a 4-tuple `(x, y, w, h)` such as `(0, 0, IMG_W, IMG_H)`. |
| `img.gamma_corr(...)` | Saturates RGB565 output to `L=100` in v4.0.1; avoid in synthesized firmware. |
| OV5640 hardware ISP (`set_saturation(3)`, `set_contrast(1)`, `set_brightness(1)`) | Works cleanly at zero CPU cost (~48–56 FPS). |
| Display-to-USB HIL latency | Measured empirically at **75.5 ms** (X11/Qt + 60 Hz LCD + OV5640 + USB CDC). |
| Ambient bench lighting | A warm room lamp behind the monitor projects at `cam=(211, 34)` outside the monitor ROI; `openmv_runner.py` patches `SEARCH_ROI` to the calibrated screen ROI during bench HIL, while `deployed_main.py` keeps `SEARCH_ROI = None` for full-FOV standalone use. |
| `ubinascii.b2a_base64` | Available (used for the JPEG preview). |
| `omv.version_string()`, `omv.board_type()` | Available. |

---

## 3. Physical layout (observed and calibrated)

* The camera is mounted **rotated 90° counter-clockwise** relative to the monitor: confirmed empirically by the FOV calibrator (`rotate_cw = false` → `sensor.set_transpose(True)` + `sensor.set_vflip(True)`). Using `ROTATE_90_CW = True` (`hmirror`) produces a 180°-inverted image.
* The laptop screen sits slightly tilted away from the camera, creating a mild perspective keystone (top of the ROI spans ~117 camera px horizontally, bottom spans ~145 camera px; homography RMS = 2.06 px across 244 points).
* Usable active screen area calibrated in `config/fov_calibration.json`: **`roi_x=264, roi_y=0, roi_w=721, roi_h=740`** on the `1366 × 768` monitor.
* Note on `openmv_firmware/base_template.py`: it defaults to `ROTATE_90_CW = True`, so the Step 2 runner (`openmv_runner.py`) and Step 3 orchestrator must inject/set `ROTATE_90_CW` from `config/fov_calibration.json` (`rotate_cw = false`).
* Reference capture: `config/fov_calibration_camera.png` (and `scratch/cam_view.png` from initial probe).

> [!NOTE]
> Rotations `transpose+hmirror` (CW) and `transpose+vflip` (CCW) differ by 180°, not by a mirror flip. Both produce decodable AprilTags; the correct one is identified by the position of the IDs (ID 0 top left). The calibrator checks this automatically through the sign of the homography Jacobian and flipped `CW -> CCW` automatically during `--auto`.

---

## 4. Defects found in existing files

| File | Defect | Action |
| :--- | :--- | :--- |
| `openmv_firmware/base_template.py` | Syntactically invalid: indentation lost in the `if/else` and the `while True` loop, plus stray Markdown fences (```` ``` ````) inside the code. | **Fixed** (logic preserved; indentation and fences repaired). |
| `openmv_firmware/deployed_main.py` | Exact copy of the broken `base_template.py`. | **Pending update** (will be fixed/replaced via Step 3 promotion, or synced from `base_template.py`). |
| `agent/*.py`, `sar_simulator/env_generator.py`, `evaluation/metrics.py`, `evaluation/openmv_runner.py` | Empty files (stubs). | Implemented in Steps 1–3. |
