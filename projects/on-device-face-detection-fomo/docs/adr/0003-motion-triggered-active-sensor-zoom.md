# ADR-0003: Foveación Activa — Zoom Hardware 2× Disparado por Movimiento (`AUTO_ZOOM`)

- **Estado:** Aceptado
- **Fecha:** 2026-11-27

## Contexto
En las pruebas HITL previas (`QVGA` y `VGA_ZOOM` fijo) se comprobó que:
1. En `QVGA (320×240)` el detector `HaarCascade` logra `99%` Recall y `26–35 FPS` hasta `~1.2 m`, pero pierde rostros a `>= 1.5 m` al caer por debajo de `~35 px` (suelo físico de `24×24 px`).
2. El modo `VGA_ZOOM` fijo (`sensor.VGA` + `set_windowing((160, 120, 320, 240))`) recupera detección a `> 1.28 m` a `21–39 FPS`, pero al reducir el campo de visión a la mitad, cualquier desplazamiento lateral deja la cabeza fuera de la ventana central fija.
3. En OpenMV firmware `v4.0.1` (OV5640) hemos verificado empíricamente que:
   - Cambiar dinámicamente entre `sensor.QVGA` y `sensor.VGA + set_windowing((wx, wy, 320, 240))` mantiene todos los fotogramas en `320×240` (`0 MemoryError`, buffers SDRAM `prev_fb`/`diff_fb` fijos) con latencia de cambio `~330–450 ms`.
   - `set_windowing((wx, wy, 320, 240))` opera en el espacio ya volteado tras `hmirror=True, vflip=True` (`(0,0)` es la esquina superior izquierda de `QVGA`, `(320,240)` la inferior derecha), por lo que el mapeo directo `wx = 2*cx - 160`, `wy = 2*cy - 120` es exacto.

## Decisión
Implementar el modo **`AUTO_ZOOM`** (foveación activa en 2 estados) en `openmv_firmware/base_template.py`, `agent/firmware_builder.py` y `openmv_firmware/deployed_main.py`:
1. **Estado `WIDE` (`sensor.QVGA`, `320×240`):** ejecuta `HaarCascade` en campo de visión completo. Si no hay rostro confirmado, calcula diferencia de fotogramas (`diff_fb.difference(prev_fb)` + `mean(1)` + `find_blobs`) usando dos framebuffers SDRAM pre-asignados fuera del bucle. Tras `MOTION_CONFIRM = 2` frames consecutivos con un blob de movimiento válido (descartando cambios globales de luz >65% del área), calcula la ventana `VGA` centrada en la parte superior del blob (`y + 0.35*h`, donde se ubica la cabeza) y conmuta a estado `ZOOM`.
2. **Estado `ZOOM` (`sensor.VGA` + `set_windowing((wx, wy, 320, 240))`):** ejecuta `HaarCascade` con zoom hardware 2× sobre la ROI de movimiento. Si engancha un rostro y éste se acerca a los bordes de la ventana (`< 50 px` del margen), re-centra la ventana `VGA` (paneo PTZ digital). Si no detecta rostro durante `ZOOM_HOLD_FRAMES` (`24` frames ≈ 1 s), vuelve automáticamente a `WIDE` refrescando `prev_fb`.
3. **Extensión retrocompatible de `TELEMETRY:`:** añadir campos opcionales `"mode":"wide"|"zoom"`, `"zoom":[wx,wy,320,240]` y `"motion":[x,y,w,h]` (o `null`).

## Consecuencias
- **Positivas:** Combina campo de visión completo (`QVGA`) con alcance 2× (`VGA` nativo) y seguimiento lateral sin perder resolución ni superar el presupuesto de memoria (`2×76 KB` en 32 MB SDRAM).
- **Negativas / Riesgos:** El cambio de modo de sensor `QVGA <-> VGA` toma `~330–450 ms` (2 frames descartados); un movimiento muy rápido de cruce puede salir de la ventana antes del cambio, mitigado por el tamaño generoso de la ventana `320×240` (`50%` del ancho total) y el paneo automático al enganchar rostro.
