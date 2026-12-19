# Arquitectura Técnica, Fundamentos Físico-Matemáticos e Intervención Agéntica en SAR-EDGE-FORGE

Este documento describe de principio a fin el funcionamiento del sistema **SAR-EDGE-FORGE**, tanto a **alto nivel** (flujo operativo y módulos del estudio standalone) como a **bajo nivel técnico y físico** (modelo óptico, geometría proyectiva 3D, segmentación perceptual en OpenMV y cinemática métrica), detallando exactamente **dónde y cómo interviene la Agentic AI** y dónde se mantiene lógica determinista.

---

## 1. Visión General de Alto Nivel

**SAR-EDGE-FORGE** transforma una cámara embebida **OpenMV Cam H7 Plus** (sensor OV5640, MicroPython sobre Cortex-M7 + 32 MB SDRAM) en un nodo de percepción métrica para búsqueda y rescate (**SAR**) sobre el suelo, orquestado desde la aplicación unificada [`sar_edge_studio.py`](../sar_edge_studio.py).

El sistema opera en **cuatro pasos secuenciales** respaldados por un **Gestor de Perfiles Reutilizables** ([`evaluation/calibration_manager.py`](../evaluation/calibration_manager.py)) y un **Constructor Modular de Firmware de 3 Secciones** ([`agent/firmware_builder.py`](../agent/firmware_builder.py)):

```mermaid
flowchart TD
    G["Gestor de Perfiles (CalibrationManager)\nconfig/profiles/{intrinsics,extrinsics}/"]
    P1["Paso 1 (Opcional): Calibracion Intrinseca sin papel\nevaluation/intrinsics_calibrator.py\nTablero en pantalla 345x195 mm -> K, D"]
    P2["Paso 2: Calibracion Extrinseca en suelo\nevaluation/extrinsics_calibrator.py\nAprilTag TAG36H11 en movil 64mm -> n, H_cm, tilt, H_pix_to_cm"]
    B["Constructor Modular 3 Secciones\nagent/firmware_builder.py\nINTRINSICS + EXTRINSICS + VISION_CORE -> deployed_main.py"]
    P3["Paso 3: Validacion Fisica Guiada (HITL)\nevaluation/physical_guided_gui.py\nSub-estado A (guia) + Sub-estado B (100 frames)"]
    AG["Asistencia Agentic AI (Opcional / ante fallo)\nAgenticPhysicalTuner + LLMSynthesizer + AST Validator"]
    P4["Paso 4: Interactive SAR Floor Radar\nevaluation/sar_floor_radar.py\nCamara 2x + Radar metrico 2D en cm (SAR + Obstaculos)"]

    P1 -->|Opcional o reutilizable| G
    G -->|K, D activos o fallback nominal| P2
    P2 -->|Guarda pose del tripode| G
    G --> B
    B --> P3
    P3 -->|Recall < umbral o FPR > 8% o tecla A| AG
    AG -->|Nuevo VISION_CORE validado| B
    B --> P4
```

### Separación Modular de Firmware (3 Secciones)
Para no re-entrenar ni modificar el detector cada vez que cambia la posición del trípode o se cambia de cámara, [`agent/firmware_builder.py`](../agent/firmware_builder.py) compila [`openmv_firmware/deployed_main.py`](../openmv_firmware/deployed_main.py) en tres bloques independientes:
1. `# [SECTION: INTRINSICS]`: parámetros de orientación física del sensor, control de exposición y matriz $K$ + distorsión $D$.
2. `# [SECTION: EXTRINSICS]`: polígono del área calibrada `FLOOR_POLY_PX`, homografía inversa `H_PIX_TO_CM` y función MicroPython `pixel_to_cm(u, v)`.
3. `# [SECTION: VISION_CORE]`: algoritmo de segmentación cromática, seguimiento cinemático y telemetría `TELEMETRY:{...}`.

---

## 2. Física del Sensor OV5640 y Control de Exposición (OpenMV Firmware v4.0.1)

Antes de cualquier cálculo geométrico, el firmware en cámara controla las restricciones físicas del sensor **OV5640** sobre resolución **QVGA** (`320 x 240` nativa):

1. **Orientación física en montaje vertical (`90°`):**
   - `sensor.set_transpose(True)` intercambia ejes a `240 x 320` (modo retrato), combinado con `sensor.set_vflip(True)` para montaje `"ccw"` (actualmente calibrado) o `sensor.set_hmirror(True)` para `"cw"`.
   - **Peculiaridad de firmware v4.0.1:** `sensor.width()` y `sensor.height()` siguen devolviendo `(320, 240)` tras activar la transposición. Por ello todos los scripts toman un snapshot inicial `_init_img = sensor.snapshot()` y leen `IMG_W = _init_img.width()` (`240`) e `IMG_H = _init_img.height()` (`320`).
2. **Estabilización de ganancia y balance de blancos:**
   - Tras `sensor.skip_frames(time=1500)`, se bloquean `sensor.set_auto_gain(False)` y `sensor.set_auto_whitebal(False)` para evitar variaciones dinámicas de tono `a/b` durante una prueba.
   - Se evita `sensor.set_gainceiling(...)` porque en v4.0.1 corrompe el AEC llevando la luminancia media a saturación (`L ≈ 99`).
3. **Compensación física de baja iluminación (`LOW_LIGHT_BOOST`):**
   - En habitaciones con iluminación tenue (`l_mean() < 26` en escala CIE $L^* \in [0, 100]$), la autoexposición del OV5640 se satura en ~`101 ms` y ganancia `23.8 dB`, comprimiendo el canal cromático rojo-naranja (`a_max ≈ +8`).
   - Cuando `EXPOSURE_US == 0` y `LOW_LIGHT_BOOST == True`, el firmware calcula una extensión proporcional de tiempo de integración:
     $$\text{exp}_{\text{target}} = \min\Big(240000,\ \max\Big(160000,\ \text{int}\Big(\text{exp}_{\text{actual}} \cdot \frac{28.0}{\max(6.0, L_{\text{mean}})}\Big)\Big)\Big)\ [\mu\text{s}]$$
   - Aumentar la exposición hasta `160–240 ms` eleva la relación señal/ruido de fotones y expande la respuesta cromática del objetivo (`a_max` de `+8` a `+39`), reduciendo la tasa máxima de cuadros a ~`14.3–14.7 FPS` (`1 / ~0.068 s` por fotograma efectivo entre lectura y procesado).

---

## 3. Paso 1 (Opcional): Calibración Intrínseca sin Papel

**Módulo:** [`evaluation/intrinsics_calibrator.py`](../evaluation/intrinsics_calibrator.py)  
**Salida:** [`config/camera_intrinsics.json`](../config/camera_intrinsics.json) + perfiles en `config/profiles/intrinsics/`

### 3.1 Qué hace a alto nivel
Muestra un tablero de ajedrez a pantalla completa en el monitor del portátil (sin impresora), captura `12` vistas desde distintos ángulos y distancias al pulsar `ESPACIO` (o en modo `--auto`), y calcula los parámetros internos permanentes de la lente y el sensor. **Es opcional** porque una vez calibrada la lente puede guardarse y reutilizarse en todas las sesiones posteriores; si se omite por completo, el sistema emplea una distancia focal nominal OV5640 (`fx = fy = 295 px`).

### 3.2 Base técnica y física del algoritmo
1. **Calibración métrica física en monitor:**
   - Dadas las dimensiones físicas reales del panel (`345 x 195 mm`) y su resolución en píxeles (`1366 x 768 px` detectados vía `xrandr`), cada cuadro del tablero de `cols=9 x rows=6` esquinas interiores ocupa `sq_px` píxeles en pantalla, cuya medida física real es:
     $$s_w = \text{sq\_px} \cdot \frac{W_{\text{mm}}}{10 \cdot S_w}\ [\text{cm}], \qquad s_h = \text{sq\_px} \cdot \frac{H_{\text{mm}}}{10 \cdot S_h}\ [\text{cm}]$$
2. **Modelo de cámara *pinhole* + distorsión Brown-Conrady:**
   - Un punto 3D del plano del monitor $P_c = [X_c, Y_c, Z_c]^T$ en coordenadas de cámara se proyecta en coordenadas normalizadas $x' = X_c/Z_c,\ y' = Y_c/Z_c,\ r^2 = x'^2 + y'^2$.
   - La distorsión radial $(k_1, k_2, k_3)$ y tangencial $(p_1, p_2)$ transforma $(x', y')$ en $(x'', y'')$:
     $$x'' = x'(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2 p_1 x' y' + p_2(r^2 + 2x'^2)$$
     $$y'' = y'(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y'^2) + 2 p_2 x' y'$$
   - Finalmente, la matriz intrínseca $K$ proyecta a píxeles:
     $$u = f_x x'' + c_x, \qquad v = f_y y'' + c_y, \qquad K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$
3. **Detección subpíxel y ajuste:**
   - Se detectan esquinas con `cv2.findChessboardCorners` (`ADAPTIVE_THRESH + NORMALIZE_IMAGE`), se refinan al gradiente local con `cv2.cornerSubPix` (ventana `5 x 5`, convergencia `0.001 px`) y se optimizan $K$ y $D=[k_1, k_2, p_1, p_2, k_3]$ mediante `cv2.calibrateCamera` (método de Zhang + Levenberg-Marquardt).
   - **Resultado real calibrado:** `fx = 339.15 px`, `fy = 342.15 px`, `cx = 117.59 px`, `cy = 176.27 px`, error de reproyección `RMS = 1.4998 px` (`12/12` vistas).

---

## 4. Paso 2: Calibración Extrínseca en Suelo con Teléfono Móvil

**Módulo:** [`evaluation/extrinsics_calibrator.py`](../evaluation/extrinsics_calibrator.py)  
**Salida:** [`config/floor_extrinsics.json`](../config/floor_extrinsics.json) + perfiles en `config/profiles/extrinsics/`

### 4.1 Qué hace a alto nivel
Calcula la geometría real entre la cámara (montada en un trípode) y el plano del suelo usando únicamente **un teléfono móvil tumbado en el suelo** que muestra un AprilTag `TAG36H11` ID `0` ([`config/mobile_tag/mobile_tag.html`](../config/mobile_tag/mobile_tag.html), `72 mm` fondo blanco y `64 mm` cuadrado negro). El usuario coloca el móvil en `5` puntos guiados (mínimo `3`) dentro del campo de visión y el sistema deduce la altura del trípode, el ángulo de inclinación y la transformación exacta **píxel $\leftrightarrow$ centímetros del suelo**.

### 4.2 Base técnica, óptica y física del algoritmo
El problema físico consiste en recuperar la orientación $\mathbf{n}$ del plano del suelo respecto al eje óptico $+Z$, la altura $H_{\text{cam}}$ de la cámara sobre el suelo y la homografía plana $H_{\text{pix}\to\text{cm}}$ a partir de $M \ge 3$ observaciones de **un único cuadrado rígido de lado físico conocido** $L = 6.4\ \text{cm}$ sobre el mismo plano:

1. **Corrección de distorsión y haces de rayos 3D:**
   - Para las 4 esquinas detectadas en cada colocación $m \in \{1..M\}$, se elimina la distorsión de lente con `cv2.undistortPoints(corners, K, D, P=K)`.
   - Cada vértice corregido $(u_i, v_i)$ define un rayo 3D en el sistema de la cámara:
     $$\mathbf{r}_i = K^{-1} \begin{bmatrix} u_i \\ v_i \\ 1 \end{bmatrix}$$
2. **Intersección rayo-plano normalizado ($\mathbf{n}\cdot\mathbf{X} = 1$):**
   - El plano del suelo en coordenadas de cámara a distancia perpendicular unidad se parametriza mediante dos ángulos $(\alpha_x, \alpha_y)$:
     $$\mathbf{n}(\alpha_x, \alpha_y) = \frac{[\sin\alpha_x,\ \sin\alpha_y,\ \cos\sqrt{\alpha_x^2 + \alpha_y^2}]^T}{\|\cdot\|}$$
   - La intersección de cada rayo con el plano normalizado ocurre en:
     $$\mathbf{q}_i = \frac{\mathbf{r}_i}{\mathbf{n}^T \mathbf{r}_i}$$
3. **Función objetivo física (invariante de forma cuadrada + escala global constante):**
   - Si $\mathbf{n}$ coincide con la normal verdadera del suelo, **todo cuadrado real en el suelo debe proyectarse al plano normalizado manteniendo**:
     1. **Cuadratura interna** en cada colocación $m$: los 4 lados $e_0, e_1, e_2, e_3$ deben ser iguales entre sí ($e_j \approx \bar{e}_m$), ambas diagonales iguales ($d_1 \approx d_2$) y cumpliendo $d \approx \sqrt{2}\,\bar{e}_m$:
        $$\mathcal{L}_{\text{sq}} = \frac{1}{M}\sum_{m=1}^{M}\left[ \sum_{j=0}^{3}\left(\frac{e_{m,j}-\bar{e}_m}{\bar{e}_m}\right)^2 + \left(\frac{d_{m,1}-d_{m,2}}{\bar{e}_m}\right)^2 + \left(\frac{\frac{d_{m,1}+d_{m,2}}{2} - \sqrt{2}\bar{e}_m}{\bar{e}_m}\right)^2 \right]$$
     2. **Consistencia métrica global:** dado que las $M$ capturas pertenecen al mismo teléfono de `6.4 cm` sobre el mismo suelo, todas las aristas normalizadas deben compartir idéntica escala:
        $$\mathcal{L}_{\text{scale}} = \frac{\text{Var}(\{e_{m,j}\})}{\text{Mean}(\{e_{m,j}\})^2}$$
   - Se minimiza $\mathcal{L}(\alpha_x, \alpha_y) = \mathcal{L}_{\text{sq}} + 4.0\,\mathcal{L}_{\text{scale}}$ mediante barrido grueso (`25 x 25` sobre $[-0.95, 0.95]$ rad) seguido de descenso multi-escala por coordenadas (`step` $\in \{0.08, 0.03, 0.01, 0.003, 0.001\}$ rad).
4. **Recuperación de altura, inclinación y homografía métrica:**
   - La altura perpendicular real cámara–suelo y la inclinación del trípode resultan directamente de la escala absoluta del tag (`6.4 cm`):
     $$H_{\text{cam}} = \frac{6.4}{\text{Mean}(\{e_{m,j}\})}\ [\text{cm}], \qquad \theta_{\text{tilt}} = \arccos(|n_z|)$$
   - Se construye una base ortonormal 2D $(\mathbf{e}_x, \mathbf{e}_y)$ sobre el plano del suelo (proyectando el eje $+X$ de cámara y tomando $\mathbf{e}_y = \mathbf{n} \times \mathbf{e}_x$), se trasladan todos los vértices proyectados $H_{\text{cam}}\mathbf{q}_i$ al primer cuadrante $[0..W_{\text{floor}}] \times [0..H_{\text{floor}}]$ y se ajusta la homografía plana $3\times 3$ `H_pix_to_cm` mediante DLT (`cv2.findHomography`).
   - **Medición real verificada:** `H_cam = 49.77 cm`, `tilt = 53.65°`, área calibrada `16.38 x 25.85 cm`, `RMS = 0.0000 cm` en los puntos de ajuste.

---

## 5. Paso 3: Validación Física Guiada HITL y Núcleo de Visión SAR

**Módulo:** [`evaluation/physical_guided_gui.py`](../evaluation/physical_guided_gui.py)  
**Firmware ejecutado:** [`openmv_firmware/deployed_main.py`](../openmv_firmware/deployed_main.py)

### 5.1 Qué hace a alto nivel
Permite evaluar el rendimiento real sobre objetos físicos colocados en el suelo en dos sub-estados:
- **Sub-estado A (Guía visual + audio):** emite un pitido de atención (`play_attention_cue`) y superpone sobre el vídeo en directo **1 rectángulo rojo (`OBJETIVO SAR`)** y **$N$ rectángulos negros (`DISTRACTOR ADVERSARIO`)**, además de las zonas acumuladas de **detectabilidad** (verde) y **límite de fallo** (rojo). El usuario coloca los objetos y pulsa `ESPACIO`.
- **Sub-estado B (Evaluación pura):** bloquea los rectángulos como *Ground Truth*, cambia la OpenMV a telemetría pura sin JPEG durante `100` fotogramas y calcula `Recall`, `IoU`, error de centroide, `FPR` (penalizando `1.5x` cada detección falsa en un distractor), `FPS` y `Fitness`.

### 5.2 Física del muestreo por distancia y escalado de cajas
- Las ubicaciones de prueba siguen `range_tier` $\in [0..4]$ (`0 = cercano`, `4 = lejano`), variando la coordenada vertical normalizada según $y_{\text{frac}} = 0.72 - 0.145 \cdot \text{tier}$.
- A mayor distancia proyectada en perspectiva, la huella aparente del objeto en píxeles se contrae; por ello `generate_placement_rects` utiliza cajas compactas iniciales (`28x22 px` en tier 0 hasta `14x11 px` en tier 4) y, tras cualquier ronda válida (`Recall >= 0.30`), re-escala dinámicamente el tamaño de caja con el factor de perspectiva y la mediana real medida (`detected_size * 1.15`).

### 5.3 Algoritmo de detección SAR en MicroPython (`VISION_CORE`)
1. **Espacio de color CIE $L^*a^*b^*$:**
   - La cámara trabaja en RGB565 pero segmenta en CIE $L^*a^*b^*$ (`L ∈ [0,100]`, `a,b ∈ [-128,127]`). La componente **`a` (eje verde–rojo)** y **`b` (eje azul–amarillo)** desacoplan la cromaticidad del objetivo naranja internacional respecto a las variaciones de intensidad luminosa `L` producidas por sombras o ángulos de incidencia.
2. **Arquitectura en cascada de 4 pasadas:**
   - **Pasada 1 (`CORE_THRESH` = `[(16, 90, 18, 127, -4, 127)]`):** busca núcleos naranja de alta pureza cromática (`CORE_MIN_PX = 20`), rechazando distractores apagados (cartón, madera, piel).
   - **Pasada 2 (`SMOKE_THRESH` = `[(12, 92, 13, 127, -10, 127)]`):** respaldo cuando hay atenuación por baja luz/humo, activando `ADAPTIVE_L_BOOST` si $L_{\text{mean}} > 50$ y restringiendo la búsqueda a un ROI de `110 x 110 px` alrededor de la posición predicha `(track_cx + track_vx, track_cy + track_vy)`.
   - **Pasada 3 (`TRACK_THRESH` = `[(10, 96, 13, 127, -12, 127)]`):** continuidad estricta tras `track_hits >= 2` dentro de una ventana `64 x 64 px` a paso denso (`stride = 1`).
   - **Pasada 4 (Puente SDRAM temporal):** mezcla con `temporal_fb` (`BLEND_ALPHA = 210` en `56 x 56 px`, máximo `1` frame consecutivo para no generar falsos positivos fantasma) si falla el rastreo por parpadeo PWM o transición momentánea.
3. **Filtros físicos y selección cinemática (`_blob_ok`, `_score_blob`):**
   - Descarta saturación blanca/focos incandescentes (`blob.l_mean() > 88`), formas extremas (`MAX_ASPECT = 3.20`) y baja densidad (`MIN_DENSITY = 0.25`).
   - Puntúa candidatos por $\text{px}\cdot(0.5 + \text{density})$ con bonificación `1.35x` en núcleo sólido y compuerta cinemática cuadrática (`GATE_RADIUS_SQ = 1936`, radio de `44 px` respecto a la predicción de velocidad exponencial $v_t = 0.5 v_{t-1} + 0.5 \Delta p$).
   - Proyecta el centroide final al suelo en centímetros mediante `pixel_to_cm(cx, cy)`.

---

## 6. Paso 4: Interactive SAR Floor Radar (`evaluation/sar_floor_radar.py`)

### 6.1 Qué hace a alto nivel
Presenta una interfaz interactiva dual sincronizada en tiempo real:
- **Izquierda (Cámara 2×):** vídeo `FRAME:` en directo (conmutable con `V`), polígono calibrado `FLOOR_POLY_PX`, caja verde del **SAR** y cajas naranjas de los obstáculos (`OBS#1..N`).
- **Derecha (Radar métrico 2D en cm):** mapa cenital alineado espacialmente con la cámara (borde cercano abajo, borde lejano arriba), cuadrícula de `5/10 cm`, estela de trayectoria del SAR, marcador móvil `ORIGIN` (reubicable con clic izquierdo del ratón), círculos con radio físico estimado de cada obstáculo y vector `ORIGIN -> SAR` con estado **`PATH CLEAR` / `PATH BLOCKED!`** y holgura mínima en centímetros.

### 6.2 Detección de obstáculos en SDRAM y geometría métrica
1. **Dos modos complementarios en el firmware del radar (`OBS_MODE`):**
   - **Modo `"scene"` (activo al iniciar):** calcula dinámicamente `l_mean` del fotograma y segmenta en LAB todo objeto no perteneciente al fondo uniforme (objetos más oscuros $L \le \text{lf}-10$, más luminosos $L \ge \text{lf}+18$, o con croma verde $a \le -14$, amarillo $b \ge 18$ o azul $b \le -16$).
   - **Modo `"bg_diff"` (al pulsar `B` para capturar suelo vacío):** almacena la referencia limpia en `bg_fb` (SDRAM) y en cada iteración ejecuta `work_fb.replace(img); work_fb.difference(bg_fb)`, que calcula $|R-R_{\text{bg}}|,\ |G-G_{\text{bg}}|,\ |B-B_{\text{bg}}|$ canal a canal en C nativo sobre el STM32H7. Cualquier objeto físico nuevo sobre el suelo produce $L_{\text{diff}} \ge 13$ y es segmentado independientemente de su color o textura.
2. **Exclusión del objetivo SAR (`_overlaps_sar`):**
   - Todo blob candidato cuyo centro caiga dentro de la caja SAR ampliada `±6 px` o cuya intersección supere el `22%` de su área se descarta como obstáculo para no duplicar el propio objetivo.
3. **Proyección métrica de punto de apoyo y estimación de radio físico:**
   - Un obstáculo con altura 3D visto en perspectiva oblicua (`53.65°`) tiene su centroide visual desplazado hacia arriba en la imagen respecto a su base en el suelo. Para reducir este error de paralaje, el punto proyectado es el **tercio inferior centrado** `(ocx, by + int(0.72 * bh))`, transformado a centímetros con `pixel_to_cm`.
   - Su radio físico en el suelo `r_cm` se estima proyectando los bordes laterales izquierdo y derecho `(bx, ocy)` y `(bx + bw, ocy)` a centímetros y tomando la semidistancia euclídea.
4. **Cálculo de bloqueo de corredor en el host:**
   - Para cada obstáculo $k$ en $(o_x, o_y)$ con radio $r_k$, se calcula la distancia perpendicular mínima $d_{\text{seg}}$ desde $(o_x, o_y)$ al segmento finito $\overline{\text{ORIGIN} \to \text{SAR}}$ (`point_to_segment_dist`). Si $d_{\text{seg}} \le r_k + 2.5\ \text{cm}$, la trayectoria directa se marca en rojo como **`PATH BLOCKED!`**.

---

## 7. Dónde y Cómo Interviene la Agentic AI

Tras analizar el flujo completo del proyecto, la intervención agéntica se aplica **de forma híbrida y selectiva** únicamente donde existe incertidumbre empírica o búsqueda de código/algoritmo, nunca en cálculos geométricos exactos:

| Componente | ¿Usa Agentic AI? | Justificación Técnica |
| :--- | :---: | :--- |
| **Intrínsecas (`intrinsics_calibrator.py`)** | **No** | Ecuaciones cerradas de proyección *pinhole* y optimización Levenberg-Marquardt determinista (`cv2.calibrateCamera`). |
| **Extrínsecas (`extrinsics_calibrator.py`)** | **No** | Geometría 3D exacta de haces e invariancia métrica de cuadrado `64 mm`; determinista y reproducible (`~15 ms`). |
| **Forja Offline (`forge_orchestrator.py`)** | **Sí (Autónomo)** | Bucle evolutivo Gen `0..N` donde `LLMSynthesizer` sintetiza y muta código MicroPython en `candidates/` evaluado sobre niveles `1..5` hasta promover al campeón a `deployed_main.py`. |
| **Physical Guided HIL (`physical_guided_gui.py`)** | **Híbrido (`--agentic` / tecla `A`)** | La guía visual y el cómputo de métricas (`Recall`, `IoU`, `FPR`, `Fitness`) son 100% deterministas. La Agentic AI (`AgenticPhysicalTuner`) interviene **solo cuando falla una ronda física o el usuario lo solicita**. |
| **Interactive SAR Floor Radar (`sar_floor_radar.py`)** | **No (en runtime)** | Bucle en tiempo real a máxima tasa de FPS en el microcontrolador; consume el `VISION_CORE` ya sintonizado sin latencia de red ni LLM. |

### Flujo de Intervención Agéntica en `physical_guided_gui.py` (`AgenticPhysicalTuner`)

Cuando una ronda física real no alcanza el objetivo (`Recall < target_perf_recall` o `FPR > 0.08`) con `--agentic` activado (o al pulsar `A` manualmente en el Sub-estado A):

1. **Diagnóstico empírico de la escena real (`_sample_box_lab_stats`):**
   - Toma el fotograma real capturado justo antes de evaluar (`last_preview`) y recorta el interior de la caja `target_rect` para medir en CIE $L^*a^*b^*$ la luminancia media $L_{\text{mean}}$ y los percentiles $a_{p15}$, $a_{\text{med}}$, $b_{\text{med}}$ reales del objeto físico bajo la iluminación de la sala.
2. **Síntesis de candidato (`LLMSynthesizer.synthesize`):**
   - Traduce los fallos de la ronda física a un `EvaluationReport` estructurado (niveles de iluminación, distractores y alcance lejano) y lo envía al sintetizador:
     - **Modo LLM (`--agent-backend auto` con API key o `llm`):** solicita a un modelo LLM externo una mutación algorítmica completa en MicroPython respetando las restricciones de memoria del STM32H7.
     - **Modo Heurístico Evolutivo (`heuristic` / fallback offline):** muta el genoma del detector según la causa raíz (`fpr_tight` si hay falsos positivos en distractores, `smoke_boost` / reducción de `CORE_MIN_PX` si hay pérdida de *Recall*, `merge_up` si fragmenta el objetivo y baja el `IoU`, `fps_fast` si baja de `27 FPS`).
3. **Ajuste físico sobre los umbrales reales:**
   - Si el percentil real $a_{p15}$ del objeto físico cayó por debajo del umbral `18` de `CORE_THRESH` (por ejemplo por luz cálida o tenue), ajusta dinámicamente `CORE_THRESH` y `SMOKE_THRESH` al rango empírico (`max(8, round(a_p15) - 2)`). Si falla en alcance lejano (`range_tier >= 3`), reduce el área mínima a `CORE_MIN_PX=12, SMOKE_MIN_PX=16` con `STRIDE=1`.
4. **Validación estática y re-ensamblado seguro:**
   - Verifica sintaxis AST, lista blanca de módulos MicroPython, prohibición de `alloc_extra_fb` dentro de `while` y uso correcto de `img.width()` mediante `validate_micropython_candidate`.
   - Re-ensambla las 3 secciones preservando intactos los archivos activos de intrínsecas y extrínsecas, guarda el candidato en `openmv_firmware/candidates/phys_agent_gXX_*.py` y protege contra regresiones mediante **ascenso de colina (*hill-climb*)**: solo promueve el nuevo firmware si mejora el `Fitness`, y revierte automáticamente al mejor código previo si el `Recall` cae por debajo de `0.25`.
