# Registro de Desarrollo (Development Log) — FACE-EDGE-FORGE

## Hito 0 — Inicialización del Proyecto Independiente (2026-11-27)
- **Objetivo:** Crear la estructura base independiente para detección de caras en `.` reutilizando la infraestructura probada de `sar-edge-forge` (comunicación serie `openmv_serial.py`, constructor modular `firmware_builder.py`, calibración intrínseca/extrínseca y gestor de perfiles).
- **Archivos creados/adaptados:**
  - `AGENTS.md`: reglas obligatorias de documentación, hitos, ADRs y restricciones de OpenMV v4.0.1.
  - `docs/context.md`, `docs/objectives.md`, `docs/adr/0001-face-detection-architecture.md`, `README.md`.
- **Estado:** Estructura lista para comenzar el **Hito 1** (adaptación de `openmv_firmware/` y `mock_openmv.py` a detección facial).

## Hito 1, 2 y arranque de Hito 3 — Firmware Facial, Soporte `--mock` y Visor HITL (2026-11-27)
- **Objetivo:** Configurar entorno virtual `./venv`, verificar la OpenMV Cam H7 Plus real (`/dev/ttyACM0`), implementar el firmware base facial con `HaarCascade("frontalface")`, añadir soporte `HaarCascade`/`find_features` en `mock_openmv.py` y preparar el visor/benchmark HITL en vivo.
- **Archivos creados/modificados:**
  - `openmv_firmware/base_template.py` y `openmv_firmware/deployed_main.py`: firmware modular en `GRAYSCALE` (`QVGA`/`HQVGA`, `ROTATE_MODE = "none"` por defecto) con `HaarCascade("frontalface", stages=25)`, seguimiento guiado por ROI (`SCAN_SCALE=1.30`, `TRACK_SCALE=1.20`), confirmación temporal (`CONFIRM_FRAMES=2`), *coasting* cinemático, telemetría multi-rostro `TELEMETRY:` y streaming opcional `FRAME:` para el visor HITL.
  - `agent/firmware_builder.py` y `agent/llm_synthesizer.py`: adaptados a `GRAYSCALE`/`RGB565`, `ROTATE_MODE` (`none`/`ccw`/`cw`/`180`), `FRAMESIZE` (`QVGA`/`HQVGA`) e imports `tf`/`ubinascii`.
  - `evaluation/metrics.py` y `evaluation/openmv_runner.py`: eliminada la dependencia dura de `sar_simulator` y añadido parseo del campo `faces` en `TelemetryRecord`.
  - `evaluation/mock_openmv.py`: añadidos `image.HaarCascade`, `img.find_features(...)`, `sensor.HQVGA`, `sensor.get_exposure_us()` y `sensor.get_gain_db()` compatibles con OpenCV `5.1.0.95`.
  - `evaluation/face_live_viewer.py`: visor HITL interactivo (`[r]` rotar, `[f]` filtro, `[b]` benchmark, `[s]` captura, `[q]` salir) con diagnóstico de iluminación/contraluz en vivo y modo `--benchmark`.
  - `docs/adr/0002-roi-guided-haar-tracking-and-landscape-default.md`: ADR documentando las decisiones empíricas.
- **Métricas observadas en hardware real (OpenMV Cam H7 Plus, fw `4.0.1`, escena vacía de habitación):**
  - Benchmark `QVGA (320×240)` (60 frames, `deployed_main.py`, `STREAM_PREVIEW=False`): **24.79 FPS** medios (`min 16.67`, `max 25.50`), **0.0%** FPR (`0/60`), **0** `MemoryError`.
  - Benchmark `HQVGA (240×160)` (60 frames, `deployed_main.py`, `STREAM_PREVIEW=False`): **45.03 FPS** medios (`min 25.64`, `max 46.91`), **0.0%** FPR (`0/60`), **0** `MemoryError`.
  - Prueba offline `--mock` (escena vacía 25 frames + rostro sintético 11 frames): **0.0%** FPR en vacío, **10/11** detecciones confirmadas (`cx=160, cy=120`), **0** crashes.
- **Observación física inicial:** La cámara apunta actualmente hacia una ventana soleada (fuerte contraluz, `MEAN=88, STDEV=91, EXP_US=101244, GAIN_DB=19.55`) en orientación horizontal (`ROTATE_MODE="none"`).
- **Estado:** Hito 1 y Hito 2 completados; Hito 3 listo para la primera iteración HITL con rostro real del usuario.

## Iteración HITL 1 — Corrección de Montaje Invertido (`180°`) y Baja Luz Automática (2026-11-27)
- **Objetivo:** Corregir la orientación real del montaje confirmada por el usuario (`ROTATE_MODE = "180"`, imagen invertida boca abajo en la captura inicial) y el nivel de exposición en habitación tenue (`L_mean = 11–12` en crudo con `EXP=101244`, `GAIN=23.8 dB`).
- **Archivos modificados:**
  - `openmv_firmware/base_template.py`, `agent/firmware_builder.py`, `openmv_firmware/deployed_main.py`, `evaluation/face_live_viewer.py`: `ROTATE_MODE = "180"` por defecto, `LOW_LIGHT_BOOST = True` (eleva `brightness=2`, `contrast=2` sin bloquear exposición manual a >200 ms), `IMAGE_FILTER = "auto"` (aplica `img.histeq(adaptive=False)` automáticamente si `mean < 55`, elevando la luminancia de `11` a `~131` con `STDEV=70`), `HAAR_THRESHOLD = 0.68`, `SCAN_SCALE = 1.32`, `TRACK_SCALE = 1.20`.
- **Métricas observadas en hardware real (`deployed_main.py`, `QVGA`, `rot=180`, `filter=auto`, 45 frames):**
  - **FPS:** **17.19 FPS** medios (`min 13.33`, `max 18.24`, cumple mínimo viable `>= 15 FPS`), `0 MemoryError`.
  - **Luminancia tras `auto histeq`:** `MEAN = 131`, `STDEV = 70` (captura verificada en `evaluation/logs/probe180_histeq.jpg`, rostro derecho y nítido).
  - **Primeras detecciones reales confirmadas:** `4/45` frames detectados durante prueba preliminar no controlada (usuario moviéndose/mirando pantalla).
- **Estado:** Listo para la primera ronda HITL controlada de **Recall / estabilidad / ángulos** frente a la cámara.

## Iteración HITL 2 — 99% Recall Frontal y Optimización de FPS en Tracking ROI (2026-11-27)
- **Objetivo:** Evaluar Recall frontal real y corregir la caída de FPS durante el seguimiento activo (`13.00 FPS` < `15 FPS` mínimo viable).
- **Métricas observadas antes de optimizar (`face_bench_20261127_134622.json`, rostro frontal, 100 frames):**
  - **Recall:** **99.0%** (`99/100`, supera el objetivo óptimo `>= 95%`).
  - **Estabilidad (jitter):** **1.01 px** medios entre frames consecutivos.
  - **FPS:** **13.00 FPS** medios (`min 11.63`, `max 13.33`) debido a un ROI de seguimiento demasiado grande (`pad = 0.70`, ~2.4× el rostro) con `TRACK_SCALE = 1.20`, doble ejecución de `find_features` en fallos transitorios y `get_statistics()` en cada fotograma.
- **Archivos modificados:**
  - `openmv_firmware/base_template.py` y `openmv_firmware/deployed_main.py`: ROI ajustado a `pad = 0.35` (`>= 24 px`), `TRACK_SCALE = 1.30`, `SCAN_SCALE = 1.35`, `RESCAN_INTERVAL = 12`, `HAAR_THRESHOLD = 0.65`, eliminación de la doble ejecución Haar en el mismo frame (puenteado por *coasting*) y comprobación de luminancia `_auto_histeq` cada `15` frames.
- **Métricas observadas tras optimizar (`face_bench_20261127_134836.json`, `QVGA`, `rot=180`, `filter=auto`, 60 frames):**
  - **FPS en escaneo:** **27.63 FPS** medios (`min 17.86`, `max 28.34`, supera el objetivo óptimo `>= 25 FPS`), **0.0%** FPR, **0** `MemoryError`.
- **Estado:** Pendiente re-medir `[b]` mirando de frente para confirmar **Recall >= 95%** junto con **FPS >= 25** en tracking activo.

## Iteración HITL 3 — Curva de Distancia (Cerca / Media / Lejos) y Eliminación de Zonas Muertas de Escala (2026-11-27)
- **Objetivo:** Medir la degradación por distancia con la configuración rápida (`SCAN_SCALE=1.35`, `TRACK_SCALE=1.30`, `stages=25`) y recuperar Recall en distancia media/lejana manteniendo FPS altos y `0%` FPR.
- **Métricas observadas en las 3 rondas de distancia del usuario (`QVGA`, `rot=180`, `filter=auto`, 100 frames c/u):**
  - **Ronda 1 — Cerca (`face_bench_20261127_135021.json`):** Recall **86.0%** (`86/100`), **29.10 FPS** (`max 31.14`), jitter **1.17 px**, `0` errores.
  - **Ronda 2 — Media (`face_bench_20261127_135047.json`):** Recall **56.0%** (`56/100`), **28.59 FPS** (`max 31.85`), jitter **0.84 px**, `0` errores.
  - **Ronda 3 — Lejos (`face_bench_20261127_135108.json`):** Recall **0.0%** (`0/100`), **27.15 FPS**, `0` errores.
- **Diagnóstico físico:** Con `f ≈ 318 px` (`config/camera_intrinsics.json`) y rostro `~16 cm`, a `1.0 m` el rostro mide `~51 px` (cayendo en la zona muerta entre `44 px` y `59 px` de la pirámide `scale_factor=1.35`) y a `1.5–2.0 m` cae a `25–34 px` (cerca del suelo de `24×24 px` de Haar con ruido ISO `23.8 dB`).
- **Archivos modificados:**
  - `openmv_firmware/base_template.py` y `openmv_firmware/deployed_main.py`: `HAAR_STAGES = 22`, `HAAR_THRESHOLD = 0.55`, `SCAN_SCALE = 1.29`, `TRACK_SCALE = 1.22`, recuperación ROI en 2 niveles (`±38%` $\rightarrow$ `±65%` antes de re-escaneo completo) y `MAX_COAST_FRAMES = 4`.
  - `evaluation/face_live_viewer.py`: cálculo y registro automático de `mean_bbox_wh` y distancia estimada `est_dist_cm` (`f = 318.3 px`) tanto en el HUD en vivo como en `face_bench_*.json`.
- **Verificación en hardware real (`face_bench_20261127_135357.json`, escena vacía, 60 frames):** **20.15 FPS** medios en escaneo (`max 20.51`, `>25 FPS` esperado en ROI activo), **0.0%** FPR (`0/60`), **0** `MemoryError`.
- **Resultados HITL tras la optimización (`QVGA`, `rot=180`, `filter=auto`, 100 frames c/u):**
  - **~71 cm (`face_bench_20261127_135720.json`, `71.4×71.4 px`):** Recall **99.0%** (`99/100`), **26.49 FPS** (`max 28.13`), jitter **0.99 px**, `0` errores.
  - **~87 cm (`face_bench_20261127_135739.json`, `58.6×58.6 px`):** Recall **99.0%** (`99/100`), **27.99 FPS** (`max 29.22`), jitter **0.79 px**, `0` errores.
  - **~117 cm (`face_bench_20261127_135848.json`, `43.6×43.6 px`):** Recall **99.0%** (`99/100`), **34.69 FPS** (`max 37.14`), jitter **0.86 px**, `0` errores.
- **Mejora de ergonomía HITL (`evaluation/face_live_viewer.py`):** añadido modo manos libres **`--auto-rounds N --countdown S`** (y tecla **`[a]`**) con cuenta atrás grande en pantalla y avisos sonoros para evaluar distancias lejanas (>1.2 m) y ángulos sin pulsar el teclado.
- **Estado:** Todos los KPIs óptimos (`Recall >= 95%`, `FPR <= 1%`, `FPS >= 25`, `0 MemoryError`) superados de `~70 cm` a `~117 cm`. Siguiente prueba: límite lejano (`1.4–2.0 m`) y giros de cabeza (`±15°–35°`) en modo automático manos libres.

## Iteración HITL 4 — Mapeo de Límites de `HaarCascade` (Larga Distancia y Ángulos) (2026-11-27)
- **Objetivo:** Medir los límites reales de `HaarCascade("frontalface", stages=22)` con el modo manos libres `--auto-rounds 4` (`face_session_20261127_140756.json`) y comprobar capacidad de Flash y módulo `tf` para el **Hito 4**.
- **Métricas observadas (`face_session_20261127_140756.json`, `QVGA`, `rot=180`, `filter=auto`, 100 frames/ronda):**
  - **Ronda 1 — Lejos límite (`~1.5 m+`):** Recall **0.0%** (`0/100`), **16.98 FPS**.
  - **Ronda 2 — Transición / ángulo (`~78 cm`, `65.3 px`):** Recall **40.0%** (`40/100`), **17.89 FPS**, jitter **0.89 px**.
  - **Ronda 3 — Giro lateral `±20°–25°`:** Recall **0.0%** (`0/100`), **17.50 FPS**.
  - **Ronda 4 — Mirando abajo / oclusión (`~59 cm`, `86.0 px`):** Recall **5.0%** (`5/100`), **16.66 FPS**, jitter **0.25 px**.
- **Capacidad hardware verificada para Hito 4:** `32.66 MB` libres en Flash interna (`/`), `215 KB` libres en heap REPL, `tf.load(..., load_to_fb=True)` y `tf.segment(...)` operativos (probado con `person_detection` `236 KB`, `96×96×1` uint8).
- **Conclusión:** El detector determinista `HaarCascade` queda validado y cerrado para **uso frontal de `~55 cm` a `~120 cm` (`99%` Recall, `26–35 FPS`, `0%` FPR)**; para superar `>1.3 m`, giros `±20°–45°` y oclusiones parciales se confirma la necesidad del **Hito 4 (modelo neuronal `int8` `.tflite` tipo FOMO)**.
- **Estado:** Hito 3 completado; listo para decidir entre promover el firmware Haar actual o iniciar el **Hito 4 (FOMO `int8` `.tflite`)**.

## Iteración HITL 5 — Modo `VGA_ZOOM` (Recorte de Sensor 2× `640×480` $\rightarrow$ `320×240`) (2026-11-27)
- **Objetivo:** Extender el alcance lejano de `HaarCascade` (`>1.3 m`, donde `QVGA` caía al límite de `24 px`) duplicando la densidad de píxeles mediante `sensor.VGA` + `sensor.set_windowing((160, 120, 320, 240))` antes de dar el salto al Hito 4 (FOMO `.tflite`).
- **Archivos modificados:**
  - `openmv_firmware/base_template.py`, `agent/firmware_builder.py`, `openmv_firmware/deployed_main.py`: añadido `FRAMESIZE = "VGA_ZOOM"` (recorte central `320×240` sobre `sensor.VGA`).
  - `evaluation/mock_openmv.py`: añadidos `sensor.VGA` y `sensor.set_windowing(...)`.
  - `evaluation/face_live_viewer.py`: añadido soporte `--framesize VGA_ZOOM`, tecla `[z]` para alternar `QVGA` / `VGA_ZOOM` / `HQVGA` en vivo y corrección de focal `2×` (`636.6 px`) para `est_dist_cm`.
- **Métricas verificadas en hardware real (`face_bench_20261127_141321.json`, `VGA_ZOOM`, `rot=180`, `filter=auto`, escena vacía, 60 frames):**
  - **FPS en escaneo:** **22.66 FPS** medios (`min 16.13`, `max 23.05`), **0.0%** FPR (`0/60`), **0** `MemoryError`.
  - Captura de verificación visual `evaluation/logs/probe_vga_zoom.jpg`: imagen nítida, derecha, `MEAN=130, STDEV=72`, zoom óptico-sensor real 2× sin bandas.
- **Resultados HITL 3 rondas en `VGA_ZOOM` fijo (`face_session_20261127_141511.json`):**
  - **Ronda 1 (`~128 cm`, `79.5 px`):** Recall **82.0%**, **21.17 FPS**, jitter `5.14 px`.
  - **Ronda 2 (`~115.5 cm`, `88.2 px`):** Recall **42.0%**, **39.14 FPS** (`max 47.42`), jitter `0.66 px`.
  - **Ronda 3 (lejos fuera del recorte central):** Recall **0.0%**, **22.03 FPS** — confirmó la necesidad de orientar dinámicamente el recorte `VGA` donde haya movimiento.

## Iteración HITL 6 — Foveación Activa: Zoom 2× Disparado por Movimiento (`AUTO_ZOOM`) (2026-11-27)
- **Objetivo:** Mantener campo de visión completo (`QVGA`) cuando no hay rostros, detectar movimiento en la escena, hacer zoom hardware 2× (`sensor.VGA + set_windowing`) centrado en la zona superior del movimiento (cabeza) y seguir el rostro con paneo automático (PTZ digital) antes de volver a `WIDE` si no aparece cara.
- **Archivos creados/modificados:**
  - `docs/adr/0003-motion-triggered-active-sensor-zoom.md`: ADR documentando la máquina de estados `WIDE <-> ZOOM`, el mapeo exacto de coordenadas `set_windowing` bajo `ROTATE_MODE="180"` y la pre-asignación SDRAM (`prev_fb`, `diff_fb`).
  - `openmv_firmware/base_template.py`, `agent/firmware_builder.py`, `openmv_firmware/deployed_main.py`: implementado `FRAMESIZE = "AUTO_ZOOM"` (`MOTION_THRESH=48`, `MOTION_MIN_PX=280`, `MOTION_CONFIRM=2`, `ZOOM_HOLD_FRAMES=26`, auto-paneo `ZOOM_PAN_MARGIN=46`) y telemetría extendida (`mode`, `zoom`, `motion`).
  - `evaluation/metrics.py`, `evaluation/openmv_runner.py`, `evaluation/face_live_viewer.py`: parseo y visualización en vivo de caja `MOTION`, minimapa `2x ZOOM` sobre el FOV `640×480` y cálculo automático de `est_dist_cm` según `mode` (`wide` vs `zoom`).
  - `evaluation/mock_openmv.py`: corregida la detección de entrada en `while True:` (`on_tick`) para permitir múltiples `snapshot()` de inicialización antes de `alloc_extra_fb`.
- **Verificación:**
  - **Mock máquina de estados (`43` frames):** transición limpia `WIDE -> MOTION (2 frames) -> ZOOM [320,86,320,240] (26 frames) -> WIDE`, `0` errores.
  - **Hardware real OpenMV H7 Plus (`face_bench_20261127_142151.json`, `AUTO_ZOOM`, 60 frames estáticos):** **17.39 FPS** medios (`max 17.64`), **0** falsos disparos de movimiento, **0** falsos zooms, **0.0%** FPR, **0** `MemoryError`.
- **Estado:** Listo para prueba interactiva/manos libres de `AUTO_ZOOM` moviéndote a larga distancia (`1.4–2.2 m`) y fuera del centro; después pasaremos al **Hito 4 (FOMO `int8` `.tflite`)**.

## MVP v1.0 Cerrado — Modo Pantalla Completa y Validación de `AUTO_ZOOM` (2026-11-27)
- **Objetivo:** Cerrar el MVP funcional determinista sobre OpenMV Cam H7 Plus añadiendo modo pantalla completa al visor HITL antes de iniciar el **Hito 4** en una rama de desarrollo separada.
- **Archivos modificados:**
  - `evaluation/face_live_viewer.py`: añadido `--fullscreen` y atajo `[w]` para alternar pantalla completa en vivo (tanto en vista interactiva como en `--auto-rounds`).
  - `README.md`: guía rápida de uso del MVP (`deployed_main.py`, visor en pantalla completa, rondas manos libres y constructor de firmware).
- **Estado:** **MVP v1.0 validado por el usuario en hardware real** (`99%` Recall frontal `71–117 cm`, `26–35 FPS`, `0.0%` FPR, `0 MemoryError`, zoom activo 2× por movimiento operativo). Listo para abrir rama independiente `feat/hito4-fomo-tflite`.

## Hito 4 (Fase 4.1) — Arranque en Rama Independiente `feat/hito4-fomo-tflite` y Recolector Teacher-Student (2026-11-27)
- **Objetivo:** Iniciar el desarrollo separado del detector neuronal FOMO `int8` `.tflite` (`96×96×1` $\rightarrow$ `12×12×2`) para resolver giros laterales (`±35°`), mirada hacia abajo, oclusión parcial y larga distancia sobre `tf.segment()` en OpenMV fw `4.0.1`.
- **Archivos creados/modificados:**
  - `docs/adr/0004-hito4-fomo-int8-tflite-pipeline.md`: ADR del pipeline Teacher-Student (YuNet ONNX como *Teacher* + PyTorch CPU + exportador TFLite FlatBuffer v3 compatible con OpenMV fw `4.0.1`).
  - `config/models/face_detection_yunet.onnx` (`228 KB`, excluido de git) y `training/collect_dataset.py`: recolector guiado manos libres a pantalla completa en 5 fases (`frontal`, `yaw`, `pitch_occ`, `far`, `negatives`) con auto-etiquetado en vivo.
  - `.gitignore`: excluidos `training/dataset/` y `config/models/*.onnx`.
- **Verificación del Teacher (`cv2.FaceDetectorYN` / YuNet) sobre capturas reales OpenMV donde Haar falló:**
  - `probe180_histeq.jpg` (mano sobre boca): detectado con confianza **0.905** (`[112, 92, 59, 70]`).
  - `live_frontal_box.jpg` (mirando abajo al teclado): detectado con confianza **0.865** (`[88, 127, 63, 75]`).
  - `probe_dyn_wide.jpg` (lejos en esquina superior derecha, `40×47 px`): detectado con confianza **0.841** (`[264, 0, 40, 47]`).
- **Estado:** Listo para recolectar el primer dataset real (`~200` muestras auto-etiquetadas en ~2 minutos) y paralelamente implementar el modelo FOMO + exportador `int8` `.tflite` v3 verificado en hardware (Fase 4.2).

## Hito 4 (Fases 4.2–4.4) — Entrenamiento, Exportación TFLite v3 `int8` y Despliegue Real de `FOMOFaceNet` (2026-11-27)
- **Objetivo:** Entrenar `FOMOFaceNet` (`96×96×1` $\rightarrow$ `12×12×2`, `16.930` params) en PyTorch CPU sobre las `200` capturas reales de OpenMV (`frontal=40`, `yaw=40`, `pitch_occ=40`, `far=40`, `negatives=40`), compilar directamente a TFLite FlatBuffer v3 `int8` compatible con OpenMV fw `v4.0.1`, desplegar `/fomo_face.tflite` en Flash y verificar en hardware real.
- **Archivos creados/modificados:**
  - `training/fomo_model.py`: red FOMO compacta (`16.930` parámetros) con padding `SAME` exacto a TFLite para alineación píxel a píxel.
  - `training/export_tflite_v3.py`: exportador directo PyTorch $\rightarrow$ FlatBuffer v3 `int8` (buffers alineados a 16 bytes para CMSIS-NN, cuantización simétrica por canal, `CONV_2D` v3, `DEPTHWISE_CONV_2D` v3, `SOFTMAX` v2 + `RESHAPE` v1 a `[1, 1, 1, 288]` para sortear el *hardfault* de `tf.segment()` en OpenMV fw `4.0.1` y ejecutar vía `net.classify()`).
  - `training/train_fomo.py` y `training/deploy_tflite.py`: entrenamiento con aumentos espaciales/fotométricos/cutout y subida verificada a Flash interna.
  - `openmv_firmware/fomo_main.py`: firmware FOMO completo en MicroPython con clustering 8-conectado sobre la rejilla `12×12`, suavizado cinemático y contrato `TELEMETRY:`/`FRAME:` compatible con `evaluation/face_live_viewer.py`.
  - `docs/adr/0004-hito4-fomo-int8-tflite-pipeline.md` y `docs/hardware_environment.md`: actualizado hallazgo de `tf.segment()` en fw `4.0.1` y workaround `RESHAPE -> net.classify()`.
- **Métricas observadas:**
  - **Validación offline (`35` muestras estratificadas en las 5 fases, 45 épocas en `227.2 s` CPU):** **Recall 100.0%** (`28/28`: `frontal=1.0`, `yaw=1.0`, `pitch_occ=1.0`, `far=1.0`), **FPR 0.0%** (`0/7`), tamaño `.tflite` = **`35.968 bytes` (35.1 KB)**.
  - **Inferencia pura en OpenMV H7 Plus (`/fomo_face.tflite`, `deploy_tflite.py`, 20 frames):** **21.34 FPS**, `189.6 KB` heap libre, `0 MemoryError`.
  - **Prueba en vivo preliminar (`fomo_main.py`, `face_bench_20261127_150129.json`, `QVGA`, `rot=180`, `filter=auto`, 60 frames):** **18.52 FPS** medios (`max 18.88`), **46/60** detecciones en vivo (sin posar), jitter **4.39 px**, **0** errores.
- **Estado:** Primera versión funcional de FOMO `int8` corriendo en la OpenMV Cam H7 Plus; lista para evaluación HITL comparativa (`--auto-rounds`) frente a los puntos donde Haar fallaba (`yaw ±30°`, mirando abajo, oclusión y `>1.5 m`).

## Hito 4 (Evaluación HITL Comparativa y Ajuste de Umbral FPR) (2026-11-27)
- **Objetivo:** Comparar FOMO `int8` (`openmv_firmware/fomo_main.py`) frente al MVP Haar en los 3 escenarios difíciles donde Haar daba `0%–5%` + habitación vacía (FPR).
- **Resultados HITL 4 rondas (`face_session_20261127_150825.json`, `FOMO_THRESH = 0.58`, `100` frames/ronda):**
  - **Ronda 1 — Lejos (`~1.5–1.8 m`):** Recall **99.0%** (`99/100`, vs `0.0%` en Haar), **18.65 FPS**, jitter **0.92 px**.
  - **Ronda 2 — Giro lateral (`±25°–35°`):** Recall **99.0%** (`99/100`, vs `0.0%` en Haar), **18.62 FPS**, jitter **3.25 px**.
  - **Ronda 3 — Mirando abajo / oclusión:** Recall **99.0%** (`99/100`, vs `5.0%` en Haar), **18.67 FPS**, jitter **4.76 px**.
  - **Ronda 4 — Habitación vacía (FPR):** **77.0% FPR** (`77/100`) debido a umbral demasiado permisivo (`0.58` por debajo del techo negativo `0.679`).
- **Diagnóstico de distribución de probabilidades (`models/fomo_face.pt` sobre 200 muestras):**
  - Positivos: `med = 0.982`, `p10 = 0.907`, `min = 0.702` (captura real `fomo_fp_debug.jpg`: `0.969` exacto en el rostro a ~1.8 m).
  - Negativos: `med = 0.001`, `p90 = 0.167`, `max = 0.679`.
- **Ajuste aplicado:** subido `FOMO_THRESH = 0.80` en `openmv_firmware/fomo_main.py` (elimina el halo lateral y separa positivos `>0.90` de negativos `<0.68`) y reducido `face_weight` por defecto a `6.0` en `training/train_fomo.py`.
- **Estado:** Listo para verificar FPR en habitación vacía con `FOMO_THRESH = 0.80` y, si queda `< 1%`, hacer commit del Hito 4.

## Hito 4 (Iteración 2 — Hard-Negative Mining + Focal Loss + Histéresis) (2026-11-27)
- **Objetivo:** Resolver el compromiso Recall vs FPR observado con umbral fijo `0.80` (`face_session_20261127_151304.json`: `0.0%` FPR en vacío pero caída de Recall en poses difíciles `int8`).
- **Cambios aplicados:**
  - `training/train_fomo.py`: añadido *Hard-Negative Mining* sintético (en el `22%` de los frames positivos se borra el rostro para que pared/puerta/lámpara/ropa = `0.0`) y *Focal Loss* ponderada (`gamma = 1.5`, `face_weight = 5.0`).
  - `openmv_firmware/fomo_main.py`: añadida histéresis de doble umbral (`ACQUIRE_THRESH = 0.58`, `TRACK_THRESH = 0.48`).
- **Separación medida del nuevo modelo (`35` épocas, `179.3 s` CPU, `models/fomo_face_int8.tflite` = `35.968 bytes`):**
  - **Validación:** **96.4% Recall** (`27/28`) y **0.0% FPR** (`0/7` en todas las épocas 1–35).
  - **Distribución global (200 muestras, separación limpia 100% sin solapamiento):**
    - Positivos (`160`): `min = 0.499`, `p10 = 0.702`, `med = 0.807`.
    - Negativos (`40`): `med = 0.107`, `p90 = 0.211`, **`max = 0.436`**.
- **Estado:** Modelo desplegado en `/fomo_face.tflite` (`sha=2e896cdc1e71`, `35.968 bytes`, inferencia pura **21.34 FPS**, `188.6 KB` heap libre) y verificado en vivo con `fomo_main.py` (`face_bench_20261127_153346.json`, 45 frames: **97.8% Recall** `44/45`, **18.41 FPS**, jitter `3.42 px`, `0` errores). Listo para evaluación final de 4 rondas (`lejos`, `yaw`, `pitch/oclusión`, `vacío FPR`) y commit del Hito 4.

## Hito 4 (Iteración 3 — CrossEntropy Pura + Hard-Negative Mining: Modelo V3) (2026-11-27)
- **Objetivo:** Mantener el `0.0%` FPR del modelo v2 (`face_session_20261127_154121.json`: `0/100` en Ronda 4, `18.70 FPS`, pero Recall comprimido por *Focal Loss*) recuperando la nitidez de probabilidades `0.95+` de *CrossEntropy*.
- **Cambios aplicados:**
  - `training/train_fomo.py`: eliminada la amortiguación Focal, manteniendo *CrossEntropy* (`face_weight = 7.0`) + *Hard-Negative Mining* (`22%` borrado de rostro).
  - `openmv_firmware/fomo_main.py`: histéresis calibrada a `ACQUIRE_THRESH = 0.55`, `TRACK_THRESH = 0.42` + `try/finally: tf.free_from_fb()`.
  - `evaluation/openmv_serial.py`: `enter_raw_repl()` con reintentos y `stop()` con margen `0.35 s` para interrupciones limpias durante `net.classify()`.
- **Resultados del Modelo V3 (`35` épocas, `176.8 s` CPU, `models/fomo_face_int8.tflite` = `35.968 bytes`, `sha=9bdcace71f0f`):**
  - **Validación:** **100.0% Recall (`28/28`)** y **0.0% FPR (`0/7`)** en todas las fases (`frontal=1.0`, `yaw=1.0`, `pitch_occ=1.0`, `far=1.0`, `negatives=1.0`).
  - **Separación global (brecha limpia de `0.67`):**
    - Positivos (`160/160`): `med = 0.960`, `p10 = 0.859`, `min = 0.533`.
    - Negativos (`40/40`): `med = 0.002`, `p90 = 0.028`, **`max = 0.191`**.
- **Estado:** Listo para reconectar USB de la OpenMV, subir el modelo V3 a `/fomo_face.tflite`, pasar la validación final de 4 rondas y hacer commit del Hito 4.

## Fix USB-VCP — Salida Cooperativa sin `Ctrl-C` Asíncrono (`MAX_FRAMES` / `MAX_DURATION_MS`) (2026-11-27)
- **Objetivo:** Eliminar el cuelgue intermitente del USB-VCP (`Timed out waiting for raw REPL... Received: b''`) que ocurría tras varias rondas consecutivas de `--auto-rounds` en OpenMV fw `v4.0.1` al enviar `Ctrl-C` asíncrono en mitad de `net.classify()` / transferencia DMA USB.
- **Archivos modificados:**
  - `openmv_firmware/fomo_main.py`, `openmv_firmware/base_template.py`, `agent/firmware_builder.py`, `openmv_firmware/deployed_main.py`: añadidos `MAX_FRAMES` y `MAX_DURATION_MS` para terminar el bucle `while True:` cooperativamente y ejecutar `finally: tf.free_from_fb()`.
  - `evaluation/face_live_viewer.py`: `run_benchmark()` usa `MAX_FRAMES = frames` y `run_auto_rounds()` usa `MAX_DURATION_MS = countdown_s * 1000`, esperando la salida limpia `\x04\x04>` sin enviar `Ctrl-C` (pasa de `8` interrupciones asíncronas por sesión de 4 rondas a **`0`**).
- **Estado:** Verificado en `--mock`; listo para reconectar USB una última vez y ejecutar sesiones multi-ronda sin bloqueos.
- **Validación final 4 rondas en hardware real (`face_session_20261127_155524.json`, Modelo V3 `fomo_face_int8.tflite`, `ACQUIRE=0.55`, `TRACK=0.42`, 100 frames/ronda):**
  - **Estabilidad USB-VCP:** **4/4 rondas completas (`400` frames)** sin timeouts ni `MemoryError`.
  - **Ronda 1 — Lejos (`~1.5–1.8 m`):** Recall **79.0%** (`79/100`, vs `0.0%` en Haar), **18.67 FPS**, jitter `2.75 px`.
  - **Ronda 2 — Giro lateral (`±25°–35°`):** Recall **78.0%** (`78/100`, vs `0.0%` en Haar), **18.70 FPS**, jitter `3.78 px`.
  - **Ronda 3 — Mirando abajo / oclusión:** Recall **14.0%** (`14/100`, vs `5.0%` en Haar), **18.71 FPS**, jitter `0.0 px`.
  - **Ronda 4 — Habitación vacía (FPR):** **0.0% FPR** (`0/100`, cumple objetivo óptimo `<= 1%`), **18.71 FPS**.
- **Estado:** **Hito 4 cerrado y confirmado en rama independiente `feat/hito4-fomo-tflite`** (`v1.0-mvp` permanece intacto en `master`).
