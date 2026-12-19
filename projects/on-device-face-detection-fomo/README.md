# FACE-EDGE-FORGE

Proyecto independiente de **detección y seguimiento facial en tiempo real** sobre **OpenMV Cam H7 Plus** (STM32H743 + OV5640).

## Estado Actual — MVP v1.0 (Hitos 0–3) + Hito 4 (FOMO `int8` `.tflite`)
- **Modo MVP (`HaarCascade` + `AUTO_ZOOM`):** `HaarCascade("frontalface", stages=22)` en `GRAYSCALE`, seguimiento guiado por ROI (`99%` Recall frontal en `71–117 cm`, `26–35 FPS`, `0.0%` FPR, `0 MemoryError`) y zoom hardware 2× disparado por movimiento (`sensor.VGA + set_windowing`) con auto-paneo PTZ digital (`openmv_firmware/deployed_main.py`).
- **Modo FOMO `int8` `.tflite` (Hito 4, rama `feat/hito4-fomo-tflite`):** red totalmente convolucional compacta (`16.930` parámetros, `35.9 KB` en `models/fomo_face_int8.tflite`, `96×96×1` $\rightarrow$ `12×12×2` $\rightarrow$ `1×1×288`) ejecutada en OpenMV fw `v4.0.1` mediante `net.classify()` (`~18.7 FPS`, `0.0%` FPR, `0 MemoryError`, detección a larga distancia `~1.5–1.8 m` y giros laterales `±25°–35°`, `openmv_firmware/fomo_main.py`).
- **Visor HITL en vivo (`evaluation/face_live_viewer.py`):** vista previa + telemetría, diagnóstico de iluminación/contraluz, distancia estimada (`est_dist_cm`), modo pantalla completa (`--fullscreen` / `[w]`) y rondas automáticas manos libres (`--auto-rounds`).

## Uso Rápido

### Modo FOMO `int8` `.tflite` (Hito 4)
```bash
# Visor en vivo a pantalla completa con FOMO int8 (requiere /fomo_face.tflite en la Flash de la OpenMV)
venv/bin/python evaluation/face_live_viewer.py --script openmv_firmware/fomo_main.py --framesize QVGA --fullscreen

# Rondas automáticas manos libres con FOMO int8
venv/bin/python evaluation/face_live_viewer.py --script openmv_firmware/fomo_main.py --framesize QVGA --fullscreen --auto-rounds 4 --countdown 7

# Benchmark puro de telemetría con FOMO int8
venv/bin/python evaluation/face_live_viewer.py --script openmv_firmware/fomo_main.py --framesize QVGA --benchmark --frames 100

# Subir / verificar el modelo int8 en la Flash de la OpenMV
venv/bin/python training/deploy_tflite.py models/fomo_face_int8.tflite --remote /fomo_face.tflite

# (Opcional) Recolectar nuevas muestras auto-etiquetadas con YuNet y reentrenar FOMO
venv/bin/python training/collect_dataset.py --fullscreen --samples-per-phase 40 --countdown 6
venv/bin/python training/train_fomo.py --epochs 35 --face-weight 7.0 --deploy
```

### Modo MVP (`HaarCascade` + `AUTO_ZOOM`)
```bash
# Visor en vivo (pantalla completa, modo AUTO_ZOOM por defecto)
venv/bin/python evaluation/face_live_viewer.py --fullscreen

# Rondas automáticas manos libres con cuenta atrás y pitidos
venv/bin/python evaluation/face_live_viewer.py --fullscreen --auto-rounds 3 --countdown 7

# Benchmark puro de telemetría (sin overhead JPEG)
venv/bin/python evaluation/face_live_viewer.py --benchmark --frames 100

# Reconstruir firmware modular (3 secciones)
venv/bin/python agent/firmware_builder.py --rotate-mode 180 --framesize AUTO_ZOOM
```


## Estructura del Proyecto
- `AGENTS.md`: Instrucciones para agentes (reglas de documentación, hitos y ADRs).
- `docs/`: Contexto técnico (`context.md`), objetivos (`objectives.md`), entorno hardware (`hardware_environment.md`), registro de hitos (`development_log.md`) y decisiones de arquitectura (`adr/`).
- `agent/`: Constructor modular de firmware (`firmware_builder.py`), sintetizador y orquestador.
- `evaluation/`: Comunicación serie (`openmv_serial.py`), visor/benchmark HITL (`face_live_viewer.py`), calibración (`intrinsics_calibrator.py`, `extrinsics_calibrator.py`, `calibration_manager.py`), simulador offline (`mock_openmv.py`) y métricas (`metrics.py`).
- `openmv_firmware/`: Plantilla base (`base_template.py`), firmware MVP (`deployed_main.py`) y firmware FOMO `int8` (`fomo_main.py`) en MicroPython.
- `training/`: Recolector Teacher-Student (`collect_dataset.py`), arquitectura (`fomo_model.py`), entrenamiento (`train_fomo.py`), exportador TFLite FlatBuffer v3 (`export_tflite_v3.py`) y despliegue a Flash (`deploy_tflite.py`).
- `models/`: Modelo cuantizado `fomo_face_int8.tflite` (`35.9 KB`).
- `config/`: Perfiles de calibración intrínseca/extrínseca reutilizables.
