# Instrucciones del Agente — FACE-EDGE-FORGE

Este repositorio es un proyecto independiente para **detección y seguimiento de caras en tiempo real sobre OpenMV Cam H7 Plus** (STM32H743, OV5640, MicroPython).

## 1. Reglas de Documentación, Hitos y ADRs (Obligatorio)

Todo agente que trabaje en este proyecto **DEBE** mantener sincronizada la documentación en `docs/` antes de dar por cerrada cualquier tarea:

1. **Hitos y Registro de Desarrollo (`docs/development_log.md`):**
   - Cada hito completado, experimento en hardware real, o cambio de arquitectura debe registrarse cronológicamente con: fecha, objetivo, archivos modificados, métricas observadas (FPS, Recall, FPR, IoU, RMS) y estado.
   - Nunca inventar métricas ni reportar pruebas como pasadas sin haberlas ejecutado tras la última edición.
2. **Decisiones de Arquitectura — ADRs (`docs/adr/`):**
   - Ante cualquier decisión técnica relevante (elección de detector: HaarCascade vs LBP vs FOMO `.tflite`, cambios en el contrato `TELEMETRY:`, cambios en calibración o pipeline de entrenamiento), crear un nuevo archivo numerado `docs/adr/NNNN-titulo-corto.md` siguiendo el formato:
     - **Estado** (Propuesto / Aceptado / Obsoleto)
     - **Contexto**
     - **Decisión**
     - **Consecuencias** (positivas, negativas y riesgos)
3. **Contexto Técnico (`docs/context.md`) y Objetivos (`docs/objectives.md`):**
   - Si cambia el contrato de telemetría, la orientación del sensor o los umbrales objetivo, actualizar `docs/context.md` y `docs/objectives.md` en el mismo cambio.

## 2. Entorno y Restricciones de Hardware

- **Sistema anfitrión:** Linux (consultar `docs/hardware_environment.md`). Mantener todos los archivos dentro del directorio del proyecto.
- **Hardware objetivo:** OpenMV Cam H7 Plus (MicroPython puro: `sensor`, `image`, `time`, `math`, `gc`, `ulab`, `tf`). Prohibido importar `cv2`, `numpy`, `torch`, etc. en el firmware.
- **Peculiaridades críticas del firmware OpenMV v4.0.1 (OV5640):**
  - `sensor.width()` / `sensor.height()` devuelven `320x240` incluso tras `set_transpose(True)`; leer siempre `IMG_W = _init_img.width()`, `IMG_H = _init_img.height()` tras el primer `sensor.snapshot()`.
  - No pasar `roi=None` a `find_blobs`/`get_statistics` (usar 4-tupla `(0, 0, IMG_W, IMG_H)`).
  - No llamar a `sensor.set_gainceiling(...)` ni `img.gamma_corr(...)` (saturan la imagen en v4.0.1).
  - Reservar `sensor.alloc_extra_fb(...)` siempre **fuera** del bucle `while True:`.
