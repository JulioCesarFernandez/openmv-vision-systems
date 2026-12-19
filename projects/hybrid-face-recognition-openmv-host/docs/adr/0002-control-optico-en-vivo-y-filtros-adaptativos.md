# ADR-0002: Control Óptico Bidireccional en Vivo, Filtros de Iluminación y Asistente de Enfoque

- **Estado:** Aceptado
- **Fecha:** 2026-11-27
- **Relacionado con:** [ADR-0001](0001-smart-roi-offloading-y-protocolo-binario.md)

## 1. Contexto y Motivación

En la primera prueba en vivo con el HUD de Arquitectura A sobre hardware real se observaron dos necesidades críticas:
1. **Orientación física:** Con `ccw90` (`transpose + vflip`) la imagen aparecía vertical rotada 180°, impidiendo a `HaarCascade("frontalface")` detectar caras invertidas. La orientación vertical derecha corresponde a **`cw90`** (`transpose + hmirror`), con posibilidad de rotar en caliente.
2. **Adaptación a cambios de iluminación y enfoque:** Escenas con baja luz, contraluz o cambios bruscos de iluminación degradan tanto el disparo de Haar en la H7 como la alineación YuNet/SFace en el host. Además, la OpenMV Cam H7 Plus utiliza lente M12 de enfoque manual, por lo que resulta indispensable ofrecer realce de nitidez y un medidor de enfoque en tiempo real.

## 2. Decisión

Extender la Arquitectura A con un **canal bidireccional Host ↔ H7 en vivo** y un pipeline dual de filtros ópticos y digitales:

1. **Protocolo `FROI` v2 (H7 → Host, cabecera de 38 bytes `<4sBBHBBHHHHHHHHIIHBB`):**
   - Extiende la cabecera v1 añadiendo telemetría óptica viva del sensor OV5640:
     - `exp_us` (`I`, uint32): exposición real actual en microsegundos (`sensor.get_exposure_us()`).
     - `gain_db_x10` (`H`, uint16): ganancia real en dB × 10 (`sensor.get_gain_db()`).
     - `luma_mean` (`B`, uint8): luminancia media aproximada (0–255) para diagnóstico de sub/sobreexposición.
     - `h7_filter` (`B`, uint8): filtro activo en la H7 (`0=Off, 1=CLAHE adaptativo, 2=HistEq, 3=Sharpen Laplaciano, 4=Denoise+CLAHE`).

2. **Canal de Control en Caliente (Host → H7 sobre USB VCP):**
   - El host envía comandos compactos ASCII terminados en `\n` (`SET:KEY=VAL\n`) sin reiniciar el script MicroPython ni interrumpir el streaming.
   - Parámetros ajustables en tiempo real en el ISP hardware del OV5640 (coste 0 en CPU): `AE` (auto-exposición), `EXP` (exposición manual en µs), `AG` (auto-ganancia), `GAIN` (ganancia manual en dB), `AWB` (balance de blancos), `BRI` (`-3..+3`), `CON` (`-3..+3`), `SAT` (`-3..+3`), `ORIENT` (`cw90`/`ccw90`/`landscape`/`flip180`), `FLT` (pre-filtro H7), `HAAR` (umbral Haar), `PRV` (tasa de preview), `Q` (calidad JPEG).
   - Se respetan las restricciones de firmware `v4.0.1` (`AGENTS.md`): prohibido `gamma_corr` y `set_gainceiling` en la H7.

3. **Filtros Digitales y Asistente de Enfoque en Host (`host/image_filters.py`):**
   - **CLAHE en canal L (LAB):** mejora el contraste local en rostros a contraluz o en penumbra sin distorsionar el color (< 0.5 ms).
   - **Corrección Gamma mediante LUT OpenCV:** segura y ultrarrápida en host (< 0.2 ms), compensando la prohibición de `gamma_corr` en la H7.
   - **Unsharp Mask (enfoque digital):** realza bordes faciales y detalle ocular antes de YuNet/SFace.
   - **Medidor de Enfoque en Tiempo Real (Varianza del Laplaciano + Peak Hold):** permite ajustar manualmente la lente M12 hasta alcanzar el máximo de nitidez óptica.

4. **Interfaz en Vivo y Perfiles Persistentes:**
   - Panel de deslizadores (Trackbars OpenCV/Qt) con *debounce* (80 ms) para modificar todos los parámetros en tiempo real.
   - Presets instantáneos por teclado (`1` Auto, `2` Poca Luz, `3` Contraluz, `4` Luz Fuerte), rotación en caliente (`r`) y guardado/carga automática del perfil en `config/camera_isp_profile.json` (`s`).

## 3. Consecuencias

- **Positivas:** Permite adaptar la cámara al instante ante cualquier entorno lumínico sin detener la ejecución ni editar código, mejora la tasa de acierto de `HaarCascade` y `YuNet/SFace`, y facilita el enfoque físico preciso de la lente M12.
- **Trade-offs:** Activar `H7_FILTER` pesado (`CLAHE` en H7) reduce ligeramente los FPS de la H7 respecto a `H7_FILTER=0` (~47 FPS), por lo que el usuario puede activar el filtro en H7 solo cuando la iluminación lo exija y apoyarse en los filtros del host (< 1 ms) para el resto de casos.
