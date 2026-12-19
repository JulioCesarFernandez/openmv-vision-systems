# Hybrid Face Recognition (OpenMV Smart ROI + Host CPU)

Split-compute computer vision architecture that offloads low-power region-of-interest (Smart ROI) extraction to an **OpenMV Cam H7 Plus** while executing high-accuracy face detection (**YuNet**) and face recognition (**SFace**) on a **Host CPU**.

## Architecture

1. **OpenMV Cam H7 Plus (`openmv_firmware/smart_roi_face.py`)**: captures frames, runs lightweight motion/ROI filtering, and streams cropped JPEG ROIs over USB-VCP.
2. **Host Pipeline (`host/`, `evaluation/openmv_serial.py`)**: receives ROIs over serial, runs OpenCV DNN inference with YuNet + SFace ONNX models, and matches embeddings in real time.

## Models (Not Tracked in Git)

Large `.onnx` weights are excluded via `.gitignore`. Download the official OpenCV Zoo models into `models/`:
- `models/face_detection_yunet.onnx` (YuNet)
- `models/face_recognition_sface_2021dec.onnx` (SFace)

Source: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models)

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install opencv-python numpy pyserial
# Place YuNet and SFace .onnx files in models/
```

## Documentation

- [`docs/objectives.md`](docs/objectives.md)
- [`docs/context.md`](docs/context.md)
- [`docs/hardware_environment.md`](docs/hardware_environment.md)
- [`docs/adr/`](docs/adr/) — Architecture Decision Records
