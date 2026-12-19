# ADR-0004: Arquitectura Hito 4 — Detector Facial Neuronal FOMO `int8` `.tflite` (Teacher-Student)

- **Estado:** Propuesto / En desarrollo (rama `feat/hito4-fomo-tflite`)
- **Fecha:** 2026-11-27

## Contexto
El **MVP v1.0** (`HaarCascade("frontalface")` + `AUTO_ZOOM` en `master`, tag `v1.0-mvp`) supera todos los KPIs óptimos en pose frontal de `55–120 cm` (`99%` Recall, `26–35 FPS`, `0.0%` FPR, `0 MemoryError`), pero presenta límites estructurales verificados empíricamente:
- Giros laterales de cabeza (`±20°–35°`): `0%` Recall.
- Mirada hacia abajo o oclusión parcial: `5%` Recall.
- Distancia `> 1.5 m` sin zoom previo: `0%` Recall.

En el entorno verificado se dispone de:
- **OpenMV Cam H7 Plus (fw `v4.0.1`, TFLM 2021):** `32.66 MB` de Flash interna libre, `32 MB` SDRAM y módulo `tf` nativo (`tf.load(..., load_to_fb=True)`, `tf.segment(...)`, `tf.classify(...)`).
- **Host Linux (Python `3.14.4`, CPU 4 núcleos, 7.6 GB RAM):** `opencv-python 5.1.0.95` (con `cv2.FaceDetectorYN` / YuNet), `torch 2.15.0` y `flatbuffers` con wheels nativos para Python 3.14 (sin wheel de `tensorflow` para cp314).

## Decisión
Desarrollar el **Hito 4** en la rama independiente `feat/hito4-fomo-tflite` mediante un pipeline local **Teacher-Student + FOMO `int8` `.tflite` v3**:
1. **Auto-etiquetado Teacher-Student (`training/collect_dataset.py`):**
   - Capturar frames reales directamente desde la OpenMV Cam H7 Plus (`GRAYSCALE`, `QVGA`, `ROTATE_MODE="180"`, `IMAGE_FILTER="auto"`) en rondas manos libres (frontal, giros `±35°`, mirando abajo, oclusión parcial, largas distancias y negativos de habitación vacía).
   - Usar **`cv2.FaceDetectorYN` (YuNet ONNX)** en el PC como *Teacher* para generar etiquetas precisas `(x, y, w, h)` y centroides en `training/dataset/` (excluido de git por privacidad).
2. **Arquitectura Student FOMO (`96×96×1` $\rightarrow$ `12×12×2` $\rightarrow$ `1×1×288`, `int8`):**
   - Red totalmente convolucional compacta (`16.930` parámetros, `~35.9 KB` cuantizada `int8`) compuesta **exclusivamente** por operadores compatibles con TFLM 2021 en OpenMV fw `v4.0.1`: `CONV_2D` (v3), `DEPTHWISE_CONV_2D` (v3), `RELU6` fusionado, `SOFTMAX` (v2) sobre la rejilla `12×12` (`[background, face]`) y **`RESHAPE` (v1) final a `[1, 1, 1, 288]`**.
   - **Hallazgo empírico crítico en fw `v4.0.1`:** `tf.segment()` provoca reinicio hardware (*hardfault*) incluso con modelos de 1 sola capa en esta versión de firmware (`4.0.1`, mayo 2021), mientras que `net.classify(img)` funciona de forma 100% estable. Aplanar `[1, 12, 12, 2] -> [1, 1, 1, 288]` con `RESHAPE` permite ejecutar FOMO íntegro vía `net.classify(img)` a **21.72 FPS** reales (`190.8 KB` heap libre) sin necesidad de reflashear el firmware de la placa.
3. **Entrenamiento en PyTorch CPU + Exportador TFLite FlatBuffer v3 (`training/train_fomo.py`, `training/export_tflite_v3.py`):**
   - Evitar dependencias incompatibles de TensorFlow en Python 3.14 y garantizar compatibilidad binaria exacta de versiones de operador con OpenMV fw `v4.0.1`.
   - Verificar en hardware real (`tf.load` + `tf.segment`) antes y después del entrenamiento.
4. **Despliegue y contrato compatible (`openmv_firmware/fomo_main.py`):**
   - Mantener exactamente el mismo contrato `TELEMETRY:` + `FRAME:` para reutilizar `evaluation/face_live_viewer.py` y comparar **FOMO `int8` vs MVP Haar** con las mismas rondas `--auto-rounds`.

## Consecuencias
- **Positivas:** Detección robusta ante rotaciones `±35°`, cabeza inclinada, oclusiones parciales y baja luz; 100% reproducible en local en Python 3.14 sin servicios externos; el MVP `v1.0-mvp` en `master` permanece intacto.
- **Negativas / Riesgos:** Al ser un detector de centroides (`12×12`), FOMO estima la posición exacta del rostro pero el tamaño de caja se aproxima a partir del área del blob en el mapa de calor (o combinándolo con estimación multiescala); además el modelo inicial entrenado con pocos usuarios requerirá aumento de datos / dataset público adicional si se busca generalización a terceros.
