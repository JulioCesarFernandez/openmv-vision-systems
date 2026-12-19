# Registro de Desarrollo (Development Log) — HYBRID-EDGE-FORGE

## Hito 0 — Inicialización del Proyecto Híbrido (2026-11-27)
- **Objetivo:** Crear la estructura base independiente en `.` para una arquitectura híbrida **OpenMV H7 Plus + Laptop CPU**, dejando `docs/objectives.md` y los paths de trabajo listos para ser definidos por el usuario.
- **Estado:** Estructura base creada e inicializada con Git.

## Hito 1 — Kick-Off Arquitectura A: Smart ROI Offloading y Protocolo Binario USB VCP (2026-11-27)
- **Objetivo:** Implementar y validar en hardware real (`OpenMV Cam H7 Plus` fw `v4.0.1` + `Intel Core i5-7200U`) el pipeline completo de **Arquitectura A (*Smart ROI Offloading*)** con protocolo binario `FROI` v1 sobre `pyb.USB_VCP()` y motor semántico `YuNet + SFace` en el host.
- **Decisiones documentadas:** [ADR-0001](adr/0001-smart-roi-offloading-y-protocolo-binario.md).
- **Archivos creados / modificados:**
  - `openmv_firmware/smart_roi_face.py` — Firmware MicroPython (QVGA RGB565, `HaarCascade("frontalface", stages=25)`, recorte ROI +25% padding, JPEG por `pyb.USB_VCP()`, tráfico de imagen nulo en reposo + *heartbeat* binario de 30 bytes).
  - `host/protocol.py` — Definición compartida del protocolo binario `FROI` v1 (`<4sBBHBBHHHHHHHHI`, 30 bytes).
  - `host/usb_roi_receiver.py` — Receptor serie en hilo dedicado con política *latest-frame* anti-lag y simulador `--mock`.
  - `host/face_engine.py` — Motor semántico host con OpenCV `FaceDetectorYN` (YuNet) + `FaceRecognizerSF` (SFace) y galería persistente (`config/face_gallery.json`).
  - `host/smart_roi_app.py` — Aplicación CLI con modo HUD interactivo (registro de identidad con tecla `e`) y modo `--headless` para benchmarks.
  - `evaluation/openmv_serial.py` — Recuperación automática mediante `USBDBG_SYS_RESET` si la cámara quedó en modo OpenMV IDE (12 Mbps).
  - `models/face_detection_yunet.onnx` (228 KB) y `models/face_recognition_sface_2021dec.onnx` (37 MB, excluidos de Git en `.gitignore`).
  - `AGENTS.md`, `docs/context.md`, `.gitignore`.
- **Métricas observadas en hardware real (`/dev/ttyACM0`, OV5640, fw v4.0.1 + i5-7200U, OpenCV 5.1.0):**
  - **H7 Plus (Arquitectura A pura, sin caras en escena, 5 s):** `43.54 FPS` de media (`46.3 FPS` estacionario, `21 ms/frame`), ancho de banda USB **`0.06 KB/s`** (`330 B` totales en 11 *heartbeats*), **`0` errores de sincronización**.
  - **H7 Plus (verificación streaming JPEG binario, `--preview-every 5`, 4 s):** `47.11 FPS` de media (`49.3 FPS` estacionario), `22` JPEGs binarios recibidos (`15.58 KB/s`), **`0` errores de sincronización**, **`0` paquetes perdidos**.
  - **Host CPU (`i5-7200U`, bajo carga concurrente de entrenamiento):** decodificación JPEG `0.56 ms`, verificación + 5 landmarks YuNet `9.29 ms`, embedding 128-D SFace `17.27 ms` (`self-cosine = 1.0000`) → **~27 ms totales (~37 FPS)** sobre recortes ROI.
- **Estado:** Validado end-to-end en hardware real; listo para pruebas en vivo frente a rostro y registro de identidades en HUD.

## Hito 2 — Corrección de Orientación (`cw90`), Control ISP Bidireccional en Vivo y Asistente de Enfoque (2026-11-27)
- **Objetivo:** Corregir la inversión vertical de 180° observada en prueba real (`ccw90` → `cw90`) e incorporar ajuste en caliente de exposición, ganancia, balance de blancos, brillo/contraste/saturación del OV5640, filtros de iluminación/nitidez (H7 + Host) y medidor de enfoque óptico.
- **Decisiones documentadas:** [ADR-0002](adr/0002-control-optico-en-vivo-y-filtros-adaptativos.md).
- **Archivos creados / modificados:**
  - `openmv_firmware/smart_roi_face.py` — Orientación por defecto `cw90`, protocolo `FROI` v2 (38 bytes con `exp_us`, `gain_db`, `luma_mean`, `h7_filter`), recepción en caliente de comandos `SET:KEY=VAL\n` por `pyb.USB_VCP()` y pre-filtros H7 (`0=Off`, `1=CLAHE`, `2=HistEq`, `3=Laplacian Sharpen`, `4=Denoise+CLAHE`).
  - `host/protocol.py` — Actualizado a `FROI` v2 (`<4sBBHBBHHHHHHHHIIHBB`, 38 bytes).
  - `host/image_filters.py` — Filtros digitales host (CLAHE LAB, Gamma LUT, Unsharp Mask, denoise bilateral), medidor de nitidez por varianza del Laplaciano, clasificación de luminancia y perfiles/presets persistentes (`config/camera_isp_profile.json`).
  - `host/usb_roi_receiver.py` — Soporte full-duplex `send_command()` / `send_commands()` y decodificación de telemetría ISP `FROI` v2.
  - `host/smart_roi_app.py` — Panel de controles deslizantes en vivo (`Live Camera & Lighting Controls`), barra de enfoque con *peak hold*, presets por teclado (`1`–`4`), rotación en vivo (`r`) y guardado de perfil (`s`).
- **Métricas observadas en hardware real (`/dev/ttyACM0`, OV5640, fw v4.0.1):**
  - **Orientación `cw90` + exposición/ganancia manual en caliente (`SET:EXP=45000`, `SET:GAIN=12`):** `42.7 FPS`, `Exp=44959 us`, `Gain=11.6 dB`, `Luma=158`, `0` errores de sincronización.
  - **Pre-filtro H7 CLAHE (`SET:FLT=1`):** `32.8 FPS`, `Luma=163`, `0` errores.
  - **Pre-filtro H7 Sharpen (`SET:FLT=3`):** `28.8 FPS`, `0` errores.
  - **Retorno a `SET:FLT=0`:** `0` errores tras 9 comandos en caliente consecutivos.
- **Estado:** Validado en hardware real; listo para ajuste en vivo frente a cámara.
