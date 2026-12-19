# Contexto del Proyecto — FACE-EDGE-FORGE

## 1. Propósito
Sistema de **detección y seguimiento facial en el borde (Edge AI / Computer Vision)** sobre **OpenMV Cam H7 Plus**, con calibración de cámara reutilizable, validación *Human-in-the-Loop* (HITL) en hardware real y soporte de simulación offline (`--mock`).

## 2. Plataforma Hardware
- **Cámara:** OpenMV Cam H7 Plus (STM32H743VI @ 480 MHz, 1 MB SRAM, 32 MB SDRAM, 2 MB Flash).
- **Sensor:** OV5640 en `GRAYSCALE` (por defecto para `HaarCascade`) o `RGB565`, resolución `QVGA` (`320×240` paisaje con `ROTATE_MODE="180"` por defecto para el montaje invertido actual o `"none"`, y `240×320` retrato con `"ccw"`/`"cw"`), `VGA_ZOOM` (recorte central `320×240` sobre `VGA` con zoom 2× para larga distancia) o `HQVGA` (`240×160`).
- **Comunicación PC $\leftrightarrow$ OpenMV:** USB VCP (`/dev/ttyACM0`) mediante protocolo de texto por líneas (`TELEMETRY:`, `FRAME:`, `CALIB:`, `INFO:`).

## 3. Contrato de Telemetría (`TELEMETRY:`)
Cada fotograma procesado en la OpenMV emite una línea JSON:
```json
TELEMETRY:{"fps":24.50,"detected":true,"cx":120,"cy":145,"bbox":[95,115,50,60],"conf":0.920,"faces":[[95,115,50,60,0.92]],"mode":"wide","zoom":null,"motion":null}
```
- `detected`: `true` si hay al menos una cara confirmada.
- `cx, cy, bbox, conf`: cara principal (mayor área / mejor puntuación cinemática).
- `faces`: lista compacta `[x, y, w, h, conf]` para soporte multi-rostro.
- `mode`, `zoom`, `motion` (opcionales): estado operativo (`"wide"`, `"zoom"` en `AUTO_ZOOM` o `"fomo"` en `openmv_firmware/fomo_main.py`), ventana activa `[wx, wy, 320, 240]` en espacio `VGA 640×480` y caja `[x, y, w, h]` del movimiento detectado en modo `AUTO_ZOOM`.

## 4. Arquitectura Modular y Modos de Detección
1. **MVP determinista (`agent/firmware_builder.py` $\rightarrow$ `openmv_firmware/deployed_main.py`):**
   - `# [SECTION: INTRINSICS]`: orientación del sensor, exposición (`LOW_LIGHT_BOOST`), matriz $K$ y distorsión $D$.
   - `# [SECTION: EXTRINSICS]`: geometría de escena/plano si aplica (`pixel_to_cm(u, v)`).
   - `# [SECTION: VISION_CORE]`: `image.HaarCascade("frontalface")` + filtrado temporal/cinemático + `AUTO_ZOOM` (foveación 2× disparada por movimiento).
2. **Modo neuronal FOMO `int8` (`openmv_firmware/fomo_main.py` + `/fomo_face.tflite`):**
   - Red compacta `96×96×1` $\rightarrow$ `12×12×2` $\rightarrow$ `1×1×288` (`35.9 KB`) ejecutada vía `net.classify()` en OpenMV fw `v4.0.1` con histéresis (`ACQUIRE_THRESH=0.55`, `TRACK_THRESH=0.42`) y clustering 8-conectado.
   - Ejecución: `venv/bin/python evaluation/face_live_viewer.py --script openmv_firmware/fomo_main.py --framesize QVGA --fullscreen`.
