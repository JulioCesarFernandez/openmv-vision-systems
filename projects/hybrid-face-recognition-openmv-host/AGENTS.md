# Instrucciones del Agente — HYBRID-EDGE-FORGE

Este repositorio es un proyecto independiente centrado en una **arquitectura híbrida OpenMV Cam H7 Plus + CPU del portátil**.

## 1. Paths de Trabajo (Rellenar por el usuario si aplica)
- **Workspace raíz del proyecto:** `.`
- **Entorno virtual Python (si se usa uno compartido o local):** `<path-to-venv>` (`venv/bin/python`, Python 3.14.4, OpenCV 5.1.0 con YuNet/SFace, pyserial, numpy)
- **Puerto serie OpenMV por defecto:** `/dev/ttyACM0` (auto-detectado por `evaluation/openmv_serial.py`)

## 2. Reglas de Documentación, Hitos y ADRs (Obligatorio)
Todo agente que trabaje en este proyecto **DEBE**:
1. **Hitos (`docs/development_log.md`):** registrar cada hito completado, prueba en hardware real o cambio relevante con fecha, archivos modificados y métricas observadas.
2. **ADRs (`docs/adr/`):** documentar toda decisión de arquitectura relevante (reparto de carga H7 vs CPU, protocolo serie/streaming, formato de telemetría, modelos/algoritmos) en `docs/adr/NNNN-titulo.md`.
3. **Objetivos y Contexto (`docs/objectives.md`, `docs/context.md`):** respetar los objetivos definidos por el usuario en `docs/objectives.md` y mantener `docs/context.md` sincronizado con el diseño vigente.

## 3. Restricciones de Hardware OpenMV (fw v4.0.1 / OV5640)
- En el lado **H7 (MicroPython)**: solo módulos embebidos (`sensor`, `image`, `time`, `math`, `gc`, `ulab`, `tf`). Prohibido `cv2`, `numpy`, `torch`, etc.
- Leer `IMG_W = _init_img.width()`, `IMG_H = _init_img.height()` tras `sensor.snapshot()` (no usar `sensor.width()` tras `set_transpose(True)`).
- No pasar `roi=None` a `find_blobs`/`get_statistics`; no llamar a `set_gainceiling` ni `gamma_corr`; reservar `alloc_extra_fb` fuera de `while True:`.
