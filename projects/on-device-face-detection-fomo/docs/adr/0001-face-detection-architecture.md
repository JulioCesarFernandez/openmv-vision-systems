# ADR-0001: Arquitectura Base para Detección Facial en OpenMV Cam H7 Plus

- **Estado:** Aceptado
- **Fecha:** 2026-11-27

## Contexto
El proyecto parte de la infraestructura de `sar-edge-forge` (OpenMV Cam H7 Plus, firmware `4.0.1`, OV5640, montaje vertical `240×320` o paisaje `320×240`) y cambia el dominio de detección de balizas naranjas en suelo a **detección de rostros en tiempo real**.

## Decisión
1. **Línea base determinista (`Hito 1`):** Utilizar el detector integrado `image.HaarCascade("frontalface", stages=25)` sobre `GRAYSCALE` (`img.find_features(...)`) como `VISION_CORE` inicial, combinado con suavizado cinemático del centroide principal y contrato `TELEMETRY:` compatible con `evaluation/openmv_runner.py`.
2. **Preservar la arquitectura modular de 3 secciones:** Mantener `agent/firmware_builder.py` (`INTRINSICS` + `EXTRINSICS` + `VISION_CORE`) y `evaluation/calibration_manager.py` para reutilizar perfiles de cámara sin reescribir el detector.
3. **Ruta de evolución a Deep Learning (`Hito 4`):** Dejar abierto el salto a modelos `int8` `.tflite` (p. ej. FOMO o mini-CNN verificadora) mediante el módulo `tf` nativo de OpenMV si HaarCascade resulta insuficiente ante ángulos laterales o baja iluminación.

## Consecuencias
- **Positivas:** Arranque inmediato sin necesidad de dataset previo; `15–30 FPS` en QVGA; `0` dependencias externas en el microcontrolador.
- **Negativas / Riesgos:** `HaarCascade("frontalface")` es sensible a inclinaciones fuertes de cabeza (>25°) y contraluz; requerirá `LOW_LIGHT_BOOST` o transición a FOMO `int8` en el Hito 4.
