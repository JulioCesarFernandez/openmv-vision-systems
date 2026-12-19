# ADR-0002: Seguimiento Facial Guiado por ROI, Orientación Paisaje por Defecto y Compatibilidad OpenCV 5.x

- **Estado:** Aceptado
- **Fecha:** 2026-11-27

## Contexto
Durante el arranque sobre hardware real (OpenMV Cam H7 Plus, firmware `v4.0.1`, OV5640) se observaron tres hechos empíricos clave:
1. La cámara está montada actualmente en posición **horizontal paisaje (`320×240`, `ROTATE_MODE = "none"`)**, y en firmware `v4.0.1` cambiar `sensor.set_transpose(True)` en modo `GRAYSCALE` después del primer `snapshot()` sin `sensor.reset()` corrompe el *stride* del framebuffer en bandas horizontales.
2. En `QVGA (320×240)` a fotograma completo, `HaarCascade("frontalface", stages=25)` con `scale_factor=1.25` rinde `16.84 FPS`, mientras que con `scale_factor=1.35` sube a `33.33 FPS` (y en `HQVGA 240×160` alcanza `36.23–48.08 FPS`).
3. El entorno local utiliza Python `3.14.4` con `opencv-python 5.1.0.95`, que ya no incluye el API legado `cv2.CascadeClassifier`.

## Decisión
1. **Orientación y configuración de sensor:** Usar `ROTATE_MODE = "none"` (`320×240` paisaje) como valor por defecto en `base_template.py` y `firmware_builder.py` (manteniendo soporte para `"ccw"`, `"cw"` y `"180"` configurados siempre antes del primer `snapshot()` tras `sensor.reset()`), y dejar `LOCK_EXPOSURE = False` para que la exposición/ganancia se adapten a iluminación facial real.
2. **Seguimiento guiado por ROI (`VISION_CORE`):** Ejecutar búsqueda a fotograma completo con `SCAN_SCALE = 1.30` (refresco multi-rostro cada `RESCAN_INTERVAL = 6` fotogramas) y, una vez confirmada una cara (`CONFIRM_FRAMES = 2`), rastrearla en un ROI expandido (`±70%`) con `TRACK_SCALE = 1.20` más *coasting* cinemático de hasta `3` fotogramas.
3. **Soporte offline `--mock` compatible con OpenCV 5.x:** Implementar `MockHaarCascade` en `evaluation/mock_openmv.py` con cascada de backends (`cv2.CascadeClassifier` si existe $\rightarrow$ `cv2.FaceDetectorYN` si existe modelo ONNX $\rightarrow$ detector heurístico puro NumPy/OpenCV basado en contraste frente/ojos/mejillas).

## Consecuencias
- **Positivas:** Rendimiento medido en hardware real de **24.79 FPS** sostenidos en `QVGA` (`max 25.50 FPS`) y **45.03 FPS** en `HQVGA` (`0%` FPR en escena vacía, `0` errores de memoria); simulación `--mock` 100% operativa sin descargas externas en Python 3.14 + OpenCV 5.1.
- **Negativas / Riesgos:** El detector heurístico del modo `--mock` está pensado para pruebas de integración/contrato con rostros sintéticos, no como sustituto de validación HITL sobre rostros reales con la OpenMV física.
