# SAR Vision & Hardware-in-the-Loop (HIL) Simulator

Closed-loop Search & Rescue (SAR) computer vision workbench for the **OpenMV Cam H7 Plus**, combining camera intrinsics/extrinsics calibration, synthetic & physical target simulation, 2D ground-plane radar projection, and Hardware-in-the-Loop (HIL) evaluation.

## Highlights

- **Standalone SAR Studio** (`sar_edge_studio.py`): interactive interface for running calibration, simulation, and live HIL evaluation.
- **Reusable Calibration Profiles** (`config/profiles/`): decoupled camera intrinsics and tripod/floor extrinsics JSON profiles.
- **2D SAR Simulator** (`sar_simulator/`): generates synthetic scenarios to benchmark detection algorithms before deploying to hardware.
- **OpenMV Firmware & HIL Runner** (`openmv_firmware/`, `evaluation/`): deploys candidate MicroPython scripts over USB-VCP and logs telemetry/metrics.

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt  # or install opencv-python, numpy, pyserial
python3 sar_edge_studio.py
```

## Documentation

See the [`docs/`](docs/) directory for full architecture and workflow details:
- [`docs/arquitectura_y_algoritmos_sar_edge_forge.md`](docs/arquitectura_y_algoritmos_sar_edge_forge.md)
- [`docs/step0_fov_calibration.md`](docs/step0_fov_calibration.md)
- [`docs/hardware_environment.md`](docs/hardware_environment.md)
- [`docs/objectives.md`](docs/objectives.md)
