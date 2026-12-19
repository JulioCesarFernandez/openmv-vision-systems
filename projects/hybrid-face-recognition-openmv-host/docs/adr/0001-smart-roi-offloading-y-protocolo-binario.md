# ADR-0001: Arquitectura A (Smart ROI Offloading) y Protocolo Binario USB VCP

- **Estado:** Aceptado
- **Fecha:** 2026-11-27
- **Contexto:** Kick-off del proyecto `hybrid-edge-forge` (OpenMV Cam H7 Plus + Laptop Intel Core i5-7200U).

## 1. Contexto y Motivación

El enlace USB 2.0 *Full-Speed* de la OpenMV Cam H7 Plus tiene un techo práctico de ~1,2 MB/s. Transmitir fotogramas QVGA completos codificados en Base64 vía `print()` consume CPU en la H7, desperdicia ancho de banda cuando no hay caras presentes y acumula latencia en el búfer serie del host.

Pruebas empíricas realizadas sobre la OpenMV Cam H7 Plus conectada (`/dev/ttyACM0`, fw `v4.0.1`, OV5640) confirman:
- `HaarCascade("frontalface", stages=25)` sobre `QVGA` (`RGB565`) alcanza **~44.1 FPS** sostenidos (vs ~45.0 FPS en `GRAYSCALE`).
- Recortar un ROI facial (`100×100` RGB565) y comprimirlo a JPEG (`quality=75`) ocupa **~1.6–4.0 KB** y tarda `< 1 ms`.
- En el host (`Intel i5-7200U`, AVX2, OpenCV 5.1.0), los módulos nativos `cv2.FaceDetectorYN` (**YuNet**) y `cv2.FaceRecognizerSF` (**SFace**) permiten verificación de caras, alineación con 5 puntos clave y reconocimiento facial por similitud coseno sin depender de PyTorch.

## 2. Decisión

Adoptar la **Arquitectura A (*Smart ROI Offloading*)** como primer pipeline de producción:

1. **Lado Edge (OpenMV H7 Plus — `openmv_firmware/smart_roi_face.py`):**
   - Captura en `RGB565` `QVGA` (penalización < 1 FPS respecto a escala de grises, pero entrega recortes en color óptimos para YuNet/SFace).
   - Ejecuta `image.HaarCascade("frontalface", stages=25)` a >35 FPS como disparador rápido (*proposal generator*).
   - Si detecta caras, expande cada caja un margen configurable (`+25%`, acotado a `IMG_W × IMG_H`), recorta con `img.copy(roi=...)`, comprime a JPEG y lo envía por `pyb.USB_VCP().send(...)`.
   - Si **no** hay caras en escena, **no envía bytes de imagen** (tráfico ~0 KB/s); únicamente envía un paquete binario ligero de *heartbeat* (30 bytes) cada `N` frames para telemetría de salud y FPS.
   - Opcionalmente soporta un *keyframe* de vista general a baja tasa (`PREVIEW_EVERY_N`) desactivado por defecto (`0`) para depuración o HUD enriquecido.

2. **Protocolo Binario USB VCP (`FROI` v1):**
   - Sustituye `print()` + Base64 por paquetes binarios puros enviados con `pyb.USB_VCP().send(...)`.
   - Cabecera fija de **30 bytes** en little-endian (`<4sBBHBBHHHHHHHHI`):
     - `magic` (`4s`): `b"FROI"`
     - `version` (`B`): `1`
     - `pkt_type` (`B`): `0 = HEARTBEAT`, `1 = FACE_ROI`, `2 = FULL_PREVIEW`
     - `frame_id` (`H`): contador circular de fotograma
     - `face_idx` (`B`), `face_count` (`B`): índice y total de caras en el frame
     - `img_w`, `img_h` (`H`, `H`): dimensiones efectivas del sensor (leídas tras `sensor.snapshot()`)
     - `roi_x`, `roi_y`, `roi_w`, `roi_h` (`H × 4`): coordenadas del recorte en espacio de cámara
     - `fps_x10` (`H`): FPS medidos en H7 multiplicados por 10
     - `h7_ms` (`H`): tiempo de proceso del frame en la H7 (ms)
     - `jpg_len` (`I`): longitud en bytes del payload JPEG inmediato (`0` en *heartbeat*)
   - Payload: `jpg_len` bytes crudos de JPEG.

3. **Lado Host (Laptop i5-7200U — `host/`):**
   - **Receptor sin lag (`host/usb_roi_receiver.py`):** hilo lector dedicado que sincroniza por `b"FROI"`, decodifica la cabecera y mantiene únicamente el último paquete por tipo, descartando paquetes atrasados para evitar acumulación de retardo visual.
   - **Motor semántico (`host/face_engine.py`):** sobre cada recorte JPEG recibido ejecuta `cv2.imdecode` → **YuNet** (filtra falsos positivos de Haar y extrae 5 landmarks) → **SFace** (`alignCrop` + vector 128-D + similitud coseno contra galería persistente en `config/face_gallery.json`).
   - **Recuperación automática de modo USBDBG (`evaluation/openmv_serial.py`):** si la cámara quedó en modo OpenMV IDE (`USBDBG` a 12 Mbps), el enlace envía `USBDBG_SYS_RESET` (`0x30, 0x0C, 0`) y espera la re-enumeración de `/dev/ttyACM0` antes de entrar en raw REPL.

## 3. Consecuencias

- **Positivas:**
  - Tráfico USB prácticamente nulo en reposo (< 0.2 KB/s solo por *heartbeats*).
  - La H7 opera a ~35–44 FPS y filtra la escena en hardware; el i5 solo invoca DNN cuando existe propuesta facial y sobre recortes pequeños (~100×100 px), reduciendo drásticamente el consumo de CPU y eliminando falsos positivos de Haar.
  - Protocolo extensible (`pkt_type` + `version`) compatible con futuras arquitecturas B (control dual) y C (comparador en vivo).
- **Trade-offs / Riesgos:**
  - `HaarCascade("frontalface")` es sensible a rotaciones fuertes de cabeza (perfil extremo). Como mitigación futura, el mismo protocolo soporta sustituir el disparador de la H7 por `/fomo_face.tflite` ya presente en la flash sin cambiar el lado host.
  - Al mezclar raw REPL para el arranque del script con streaming binario en el mismo VCP, no se debe deshabilitar `Ctrl-C` (`setinterrupt(-1)`) para poder detener el script limpiamente desde el host.
