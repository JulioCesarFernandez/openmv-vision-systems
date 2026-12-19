# Objetivos e Hitos — FACE-EDGE-FORGE

## 1. Métricas Objetivo (KPIs)
| Métrica | Mínimo Viable | Objetivo Óptimo |
| :--- | :---: | :---: |
| **Recall** (detección facial) | $\ge 85\%$ | $\ge 95\%$ |
| **FPR** (falsos positivos) | $\le 5\%$ | $\le 1\%$ |
| **IoU** (precisión de caja) | $\ge 0.55$ | $\ge 0.75$ |
| **FPS** en OpenMV H7 Plus | $\ge 15\ \text{FPS}$ | $\ge 25\ \text{FPS}$ |
| **Estabilidad de memoria** | `0 MemoryError` | `0 MemoryError` |

## 2. Hoja de Ruta por Hitos
- **Hito 0 — Inicialización del proyecto:** Estructura copiada desde `sar-edge-forge`, documentación base, `AGENTS.md` y ADR-0001.
- **Hito 1 — Firmware base de detección facial:** Adaptar `openmv_firmware/base_template.py` y `deployed_main.py` a `image.HaarCascade("frontalface")` (en `GRAYSCALE` o `RGB565`) con contrato `TELEMETRY:` multi-rostro.
- **Hito 2 — Soporte en simulador (`mock_openmv.py`):** Añadir soporte de `image.HaarCascade` / `find_features` en `evaluation/mock_openmv.py` para pruebas offline.
- **Hito 3 — Validación HITL y Visor Interactivo:** Adaptar `evaluation/physical_guided_gui.py` (o visor facial en vivo) para evaluar detección real con cámara USB.
- **Hito 4 — Red Neuronal `FOMO` `int8` `.tflite` (completado en `feat/hito4-fomo-tflite`):** Recolección auto-etiquetada Teacher-Student (`training/collect_dataset.py`), entrenamiento PyTorch CPU (`training/train_fomo.py`), exportación directa a TFLite FlatBuffer v3 (`training/export_tflite_v3.py`, `models/fomo_face_int8.tflite`) y despliegue en OpenMV (`openmv_firmware/fomo_main.py` ejecutado vía `net.classify()` a `~18.7 FPS` y `0.0%` FPR).
