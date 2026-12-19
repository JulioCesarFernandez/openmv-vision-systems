# Contexto del Proyecto — HYBRID-EDGE-FORGE

## 1. Arquitectura Híbrida Activa — Arquitectura A (Smart ROI Offloading + Control ISP en Vivo)
Este proyecto divide el procesamiento entre **OpenMV Cam H7 Plus** y **Laptop Intel Core i5-7200U (AVX2)** según [ADR-0001](adr/0001-smart-roi-offloading-y-protocolo-binario.md) y [ADR-0002](adr/0002-control-optico-en-vivo-y-filtros-adaptativos.md):

- **Edge (`openmv_firmware/smart_roi_face.py` — OpenMV Cam H7 Plus, fw v4.0.1, OV5640):**
  - Captura `QVGA` (`RGB565`) con orientación vertical derecha por defecto (`cw90`, rotable en caliente) y control hardware del OV5640 (exposición, ganancia, AWB, brillo, contraste, saturación) + pre-filtros opcionales (`Off`, `CLAHE`, `HistEq`, `Sharpen`, `Denoise+CLAHE`).
  - Ejecuta `HaarCascade("frontalface", stages=25)` a **30–47 FPS** según filtro activo, recorta el ROI con `+28%` de margen, lo comprime en JPEG y lo envía por `pyb.USB_VCP()` mediante el protocolo **`FROI` v2** (38 bytes `<4sBBHBBHHHHHHHHIIHBB` con telemetría viva `exp_us`, `gain_db`, `luma_mean`, `h7_filter`).
  - Acepta comandos en caliente `SET:KEY=VAL\n` desde el host sin reiniciar el script; sin caras en escena el tráfico de imagen es nulo (~`0.06 KB/s`).
- **Host (`host/` — Laptop i5-7200U, Python 3.14.4, OpenCV 5.1.0):**
  - `host/protocol.py`: definición del protocolo binario `FROI` v2.
  - `host/image_filters.py`: filtros digitales en host (LAB CLAHE, Gamma LUT, Unsharp Mask, denoise), medidor de enfoque (varianza del Laplaciano) y perfiles/presets (`config/camera_isp_profile.json`).
  - `host/usb_roi_receiver.py`: hilo lector dedicado con política *latest-frame* anti-lag, canal full-duplex `send_command()` y simulador `--mock`.
  - `host/face_engine.py`: verificación facial + 5 landmarks con **YuNet** (`models/face_detection_yunet.onnx`) y reconocimiento facial 128-D por similitud coseno con **SFace** (`models/face_recognition_sface_2021dec.onnx`) sobre galería persistente (`config/face_gallery.json`).
  - `host/smart_roi_app.py`: HUD interactivo con barra de enfoque (*peak hold*), panel de deslizadores en tiempo real (`Live Camera & Lighting Controls`), presets lumínicos (`1`–`4`), rotación en caliente (`r`) y modo `--headless`.

## 2. Infraestructura Base Reutilizada
- `evaluation/openmv_serial.py`: enlace raw-REPL con recuperación automática desde modo OpenMV IDE (`USBDBG_SYS_RESET`).
- `agent/firmware_builder.py`: constructor modular de 3 secciones (`INTRINSICS`, `EXTRINSICS`, `VISION_CORE`).
- `evaluation/calibration_manager.py` + `config/`: gestión y reutilización de perfiles intrínsecos y extrínsecos.
- `evaluation/mock_openmv.py`: simulador offline para pruebas sin cámara conectada.
