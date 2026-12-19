# OpenMV Computer Vision Systems

Monorepo of embedded computer vision, Hardware-in-the-Loop (HIL) simulation, and hybrid microcontroller + host inference systems built around the **OpenMV Cam H7 Plus**.

## Projects

| Project | Folder | Focus | Key Technologies |
| :--- | :--- | :--- | :--- |
| **SAR Vision & HIL Simulator** | [`projects/sar-vision-hil-simulator`](projects/sar-vision-hil-simulator/) | Search & Rescue target detection, camera calibration, 2D radar projection, and closed-loop HIL evaluation | OpenMV H7 Plus, Python Studio, Intrinsics/Extrinsics Calibration, HIL |
| **On-Device Face Detection (Haar + FOMO)** | [`projects/on-device-face-detection-fomo`](projects/on-device-face-detection-fomo/) | 100% on-device face detection & tracking on MCU (Haar Cascades, digital PTZ, quantized FOMO int8 TFLite) | OpenMV MicroPython, TensorFlow Lite Micro (int8), FOMO, USB-VCP |
| **Hybrid Face Recognition (OpenMV + Host CPU)** | [`projects/hybrid-face-recognition-openmv-host`](projects/hybrid-face-recognition-openmv-host/) | Split-compute architecture: OpenMV extracts Smart ROIs and streams them to a host CPU running YuNet + SFace | OpenMV Smart ROI, OpenCV DNN, YuNet, SFace ONNX, Serial/VCP |
| **Interactive Vision Presentation** | [`projects/interactive-vision-presentation`](projects/interactive-vision-presentation/) | Full-screen interactive slide deck (*El Reto del Ojo Digital*) explaining face detection & neural networks on OpenMV | React 19, Vite, Tailwind CSS, Framer Motion |

## Common Hardware

- **Camera / MCU**: OpenMV Cam H7 Plus (STM32H743, 32 MB SDRAM, MicroPython firmware)
- **Host**: Linux x86_64 laptop (Python 3.10+) connected via USB-VCP (`/dev/ttyACM0`)

## Repository Structure

```text
openmv-vision-systems/
├── README.md
├── .gitignore
└── projects/
    ├── sar-vision-hil-simulator/
    ├── on-device-face-detection-fomo/
    ├── hybrid-face-recognition-openmv-host/
    └── interactive-vision-presentation/
```

Each project is self-contained with its own firmware (`openmv_firmware/`), host evaluation/simulation tools, configuration profiles (`config/`), and architecture documentation (`docs/`).
