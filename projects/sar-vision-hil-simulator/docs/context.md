# Contexto Técnico del Problema y Especificaciones de Hardware

## 1. Descripción del Entorno Experimental (Hardware-in-the-Loop)

El banco de pruebas consta de un bucle físico-digital cerrado entre un ordenador anfitrión y la cámara inteligente:

* **Simulador SAR (OpenCV HighGUI / NumPy):** Renderiza la escena SAR en el monitor mediante `cv2.imshow` dentro de un **Área Activa Calibrada (ROI de pantalla)** delimitada por 4 marcadores fiduciales (`cv2.aruco.DICT_APRILTAG_36h11`, IDs `0, 1, 2, 3`).
* **Evaluador & Homografía:** Lee la telemetría y los fotogramas de calibración de la OpenMV por puerto serie USB, calcula la matriz de homografía $H$ entre el área activa del monitor y el sensor de la cámara, y mide el *Fitness Score* real.
* **Agente Sintetizador:** Genera y muta el código MicroPython candidato a partir de las métricas y errores obtenidos.

---

## 2. Disposición Física y Rotación de 90° de la Cámara

* **Montaje Físico:** Por estabilidad mecánica del soporte, la **OpenMV Cam H7 Plus está montada rotada 90°** respecto a la horizontal del monitor.
* **Corrección en Firmware (Obligatoria):** Para que la imagen procesada y el HUD visualizado en pantalla estén derechos sin coste de CPU, se debe activar la transposición por hardware en la inicialización del sensor:
  * Giro 90° horario: `sensor.set_transpose(True)` + `sensor.set_hmirror(True)`
  * Giro 90° antihorario: `sensor.set_transpose(True)` + `sensor.set_vflip(True)`
* **Resolución Resultante:** Al transponer `sensor.QVGA` ($320 \times 240$), el *framebuffer* útil pasa a ser **$240 \times 320\text{ px}$** (formato vertical/retrato). Todo el código debe leer dinámicamente `img.width()` e `img.height()` en lugar de asumir $320 \times 240$ fijos.
* **Ajuste de Campo de Visión (FOV Framing):** Debido a que el campo de visión de la cámara rotada es más estrecho horizontalmente que un monitor $16:9$, **los 4 marcadores fiduciales NO deben colocarse en las esquinas absolutas del monitor**, sino en las esquinas de un sub-rectángulo central calibrado (`config/fov_calibration.json`) cuya posición y escala garantizan que los 4 IDs (`0, 1, 2, 3`) entren íntegros en el sensor con margen de seguridad.

---

## 3. Especificaciones del Hardware: OpenMV Cam H7 Plus

* **Microcontrolador:** STM32H743II (ARM Cortex-M7 a 480 MHz, FPU doble precisión).
* **Memoria RAM:** **32 MB SDRAM externa** + 1 MB SRAM interna.
* **Sensor de Imagen:** OV5640 (`RGB565` / `GRAYSCALE`).
* **Uso de SDRAM:** Reservar *framebuffers* auxiliares antes del bucle principal mediante `sensor.alloc_extra_fb(sensor.width(), sensor.height(), sensor.RGB565)` para filtrado temporal frente a humo dinámico.

---

## 4. Reglas de Programación (MicroPython OpenMV)

1. **Librerías Prohibidas:** No existen `cv2`, `numpy`, `scipy`, `PIL` ni `torch`.
2. **Librerías Permitidas:** `sensor`, `image`, `time`, `math`, `gc`, `pyb`, `ulab`.
3. **Bloqueo Óptico:** Tras `sensor.skip_frames(time=1500)`, fijar `sensor.set_auto_gain(False)` y `sensor.set_auto_whitebal(False)`.
4. **Detección de Fiduciales en Calibración:** La H7 Plus puede detectar nativamente los marcadores con `img.find_apriltags(families=image.TAG36H11)` durante la fase de encuadre para reportar sus coordenadas `(cx, cy)` por puerto serie sin saturar el ancho de banda USB con vídeo crudo.

---

## 5. Contrato de Interfaz del Código Generado

En cada iteración del bucle principal, todo script candidato debe emitir una línea JSON válida por puerto serie con el prefijo `TELEMETRY:`:

```text
TELEMETRY:{"fps":34.5,"detected":true,"cx":120,"cy":160,"bbox":[102,144,36,32],"conf":0.91}

```

Durante el modo de calibración de encuadre (`CALIBRATION_MODE`), emitirá los centros de los marcadores visibles:

```text
CALIB:{"width":240,"height":320,"tags":{"0":[28,35],"1":[210,36],"2":[212,285],"3":[26,284]}}

```

---

## 6. Calibración Desacoplada y Validación con Objetos Físicos Reales (Paso 2)

Para validar y operar con **objetos físicos reales en el suelo** sin perder calibración al mover el trípode, el sistema separa los parámetros ópticos fijos de la pose física de la cámara **sin necesidad de imprimir ningún patrón**:

### 6.1 Calibración Desacoplada sin Impresión (Intrínsecos en Pantalla vs. Extrínsecos en Móvil)

| Fase | Herramienta | Soporte Físico (sin imprimir) | Frecuencia | Artefacto |
| :--- | :--- | :--- | :--- | :--- |
| **Intrínsecos fijos** | `evaluation/intrinsics_calibrator.py` | **Pantalla del portátil (`345 × 195 mm`, `1366 × 768 px`)** mostrando el tablero de ajedrez a pantalla completa con tamaño físico exacto en mm/cm | Una vez por cámara/lente | `config/camera_intrinsics.json` ($K$, $D$, `rotate_mode`) |
| **Extrínsecos dinámicos** | `evaluation/extrinsics_calibrator.py` | **Teléfono móvil en el suelo** mostrando 1 AprilTag `TAG36H11` (ID `0`): cuadrado blanco de **`72 mm`** y cuadrado negro del tag de **`64 mm`**, desplazado a **múltiples puntos guiados** por la interfaz | Cada vez que se mueve el trípode | `config/floor_extrinsics.json` (`H_pix_to_cm`, `floor_poly_px`, altura/inclinación) |
| **Ensamblador modular** | `agent/firmware_builder.py` | Automático al guardar extrínsecos | Automático tras extrínsecos | `openmv_firmware/deployed_main.py` |

#### Detalle del flujo sin impresión

1. **Intrínsecos (`intrinsics_calibrator.py`):** abre una ventana a pantalla completa en el portátil (`345 × 195 mm`) con un tablero de ajedrez cuyas casillas tienen un tamaño físico exacto calculado a partir de las dimensiones físicas del panel (`345.0 / 1366 = 0.2526 mm/px` horizontal, `195.0 / 768 = 0.2539 mm/px` vertical). El usuario apunta y orienta la OpenMV hacia la pantalla desde distintos ángulos hasta capturar `N` vistas válidas para `cv2.calibrateCamera`.
2. **Extrínsecos (`extrinsics_calibrator.py`):** genera/muestra el marcador `TAG36H11` para la pantalla del móvil (`72 mm` lado blanco exterior, `64 mm` lado negro interior del tag). En la interfaz en directo sobre la PC, muestra la imagen de la cámara y pide secuencialmente al usuario que **coloque y mueva el móvil plano sobre el suelo** por varios puntos objetivo repartidos en el campo de visión (`Punto 1` como origen/referencia inicial con `solvePnP` usando $K, D$ y lado `6.4 cm`, seguido de `Puntos 2..K` sobre la escena). Al completar los puntos guiados, calcula la homografía métrica global `H_pix_to_cm` en centímetros, el polígono del área calibrada, la altura e inclinación de la cámara y reconstruye `openmv_firmware/deployed_main.py`.

### 6.2 Firmware Modular en 3 Secciones

`agent/firmware_builder.py` ensambla `openmv_firmware/deployed_main.py` preservando tres bloques explícitos:

1. `# [SECTION: INTRINSICS]`: configuración OV5640, orientación (`"cw"`, `"ccw"`, `"none"`), matriz $K$ y distorsión $D$.
2. `# [SECTION: EXTRINSICS]`: matriz `H_PIX_TO_CM`, polígono `FLOOR_POLY_PX` y función pura en MicroPython `pixel_to_cm(u, v)`.
3. `# [SECTION: VISION_CORE]`: algoritmo de detección/tracking entrenado; invoca `pixel_to_cm(cx, cy)`, muestra coordenadas reales `(X, Y) cm` en el HUD y añade `"x_cm"` y `"y_cm"` al contrato `TELEMETRY:`.

### 6.3 Interfaz Guiada de Colocación Física (*Human-in-the-Loop*)

`evaluation/physical_guided_gui.py` ejecuta la validación física en dos sub-estados:

* **Sub-estado A (Guía Visual):** la cámara emite JPEGs ligeros (`FRAME:`), la PC avisa con señal sonora y dibuja **1 rectángulo rojo (`OBJETIVO SAR`)** y **$N$ rectángulos negros (`DISTRACTOR ADVERSARIO`)**, junto con las zonas acumuladas de **detectabilidad (verde, cercano)** y **no detectabilidad (rojo, límite lejano)**. Empieza cerca del sensor y aumenta el alcance si la detección es sencilla; si falla o no hay detección, retrocede o pide ajustar iluminación/fondo.
* **Sub-estado B (Evaluación Pura):** al pulsar `ESPACIO`, los rectángulos se fijan como *Ground Truth*, la OpenMV cambia al script candidato en modo rápido (`TELEMETRY:` sin JPEG) durante 100 fotogramas y calcula el *Fitness* real penalizando cualquier falso positivo sobre los rectángulos distractores.

### 6.4 Radar Métrico Interactivo de Posición SAR y Obstáculos

`evaluation/sar_floor_radar.py` despliega en tiempo real el firmware modular calibrado sobre OpenMV (o `--mock` offline) extendido con detección de obstáculos en el suelo y una vista dual sincronizada:

* **Panel izquierdo (cámara 2×):** flujo `FRAME:` en vivo (o snapshot inicial), polígono calibrado `FLOOR_POLY_PX`, caja verde del objetivo **SAR** con `(x_cm, y_cm)` y cajas naranjas de los obstáculos (`OBS#1..N`) detectados fuera del objetivo mediante modo automático por contraste (`scene`) o resta contra fondo de suelo vacío en SDRAM (`bg_diff` al pulsar `B`).
* **Panel derecho (radar métrico 2D en cm):** mapeo ortogonal en cm vía `H_pix_to_cm` alineado con la vista de cámara, cuadrícula de 5/10 cm, origen interactivo desplazable con clic izquierdo (`ORIGIN`), vector distancia/ángulo hacia el SAR, estela de trayectoria, radios estimados de obstáculos y comprobación de corredor libre (`PATH CLEAR` / `PATH BLOCKED!`).
* **Contrato extendido de `TELEMETRY:`:** mantiene las claves estándar (`fps`, `detected`, `cx`, `cy`, `bbox`, `conf`, `x_cm`, `y_cm`) y añade `"l_mean"`, `"obs_mode"` y `"obstacles": [[ocx, ocy, bx, by, bw, bh, ox_cm, oy_cm, r_cm], ...]`.

### 6.5 Aplicación Standalone y Gestión Reutilizable de Calibraciones

`sar_edge_studio.py` centraliza en una única interfaz de escritorio el flujo completo de puesta en marcha sin impresiones:

* **Gestor de Perfiles (`evaluation/calibration_manager.py`):** guarda y reutiliza perfiles con nombre bajo `config/profiles/intrinsics/` y `config/profiles/extrinsics/` (índice activo en `config/calibration_registry.json`). Al activar cualquier perfil guardado, actualiza los ficheros activos y reconstruye automáticamente `openmv_firmware/deployed_main.py` sin recalibrar.
* **Intrínsecas opcionales:** si ya existe un perfil de lente guardado o se decide omitir (`Omitir / Limpiar activa`), `extrinsics_calibrator.py`, `firmware_builder.py` y el radar continúan operando usando la focal nominal OV5640.
* **Asistencia Híbrida de Agentic AI en `physical_guided_gui.py`:** la calibración geométrica y la puntuación métrica permanecen 100% deterministas, mientras que `AgenticPhysicalTuner` (`--agentic` o tecla `A`) interviene solo ante fallos físicos reales (*Recall* insuficiente, falsos positivos en distractores o desplazamiento cromático por iluminación), extrayendo percentiles LAB empíricos de la caja objetivo y sintetizando/validando un nuevo `VISION_CORE` mediante `LLMSynthesizer` + `build_deployed_firmware` con protección *hill-climb* ante regresiones.


