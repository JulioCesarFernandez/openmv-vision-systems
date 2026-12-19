### 1. Reparto Óptimo de Carga Hardware

Un **Intel i5 de 7.ª generación** (arquitectura Kaby Lake, normalmente 2 núcleos/4 hilos en modelos `-7200U` o 4 núcleos en `-7300HQ`) cuenta con instrucciones vectoriales **AVX2** y gráfica integrada **Intel HD 620/630**, pero carece de GPU dedicada con CUDA. Si ejecutas PyTorch estándar en él, caerás a 8–12 FPS; si usas **OpenVINO**, **ONNX Runtime** o los módulos nativos DNN de OpenCV, superas los 35–45 FPS.

| Plataforma | Rol en el Pipeline | Tareas Ideales | Librerías / Modelos | Rendimiento Esperado |
| --- | --- | --- | --- | --- |
| **OpenMV H7 Plus** *(STM32H7 @ 480 MHz, 32 MB SDRAM)* | **Front-end óptico y disparo rápido (ROI)** | Control manual de exposición/ganancia, filtrado temporal en SDRAM, detección rápida de presencia de cara y seguimiento de servos. | `HaarCascade("frontalface")`, `/rom/fomo_face_detection.tflite`, `pyb.USB_VCP()` | **25 – 40 FPS** (latencia local $<15\text{ ms}$) |
| **Laptop i5 7.ª Gen** *(CPU AVX2 + Intel HD iGPU)* | **Coprocesador semántico y GUI** | Reconocimiento facial (identidad), malla de 468 puntos, detección de expresiones/mascarilla, anti-spoofing y HUD en pantalla grande. | **OpenCV YuNet + SFace**, **OpenVINO** (FP16 en iGPU / INT8 en CPU), MediaPipe | **30 – 50 FPS** sobre recortes ROI |

---

### 2. Tres Arquitecturas Híbridas para Detección de Caras

#### Arquitectura A: Descarga Inteligente por Recortes (*Smart ROI Offloading*) — *La más eficiente*

La OpenMV H7 Plus utiliza un enlace USB 2.0 *Full-Speed* (12 Mbps reales, unos $1{,}2\text{ MB/s}$ efectivos). Enviar fotogramas completos continuamente limita la fluidez, pero enviar **solo el recorte de la cara** elimina el cuello de botella:

1. **En la OpenMV:** Ejecuta `HaarCascade` o `FOMO` a >30 FPS. Cuando detecta una cara `(x, y, w, h)`, recorta únicamente esa región (`img.copy(roi=(x, y, w, h))`), la comprime en JPEG (~3–5 KB) y la envía por USB junto con las coordenadas.
2. **En el i5 7.ª Gen:** Recibe esos 4 KB en menos de $3\text{ ms}$ y ejecuta una red pesada de **reconocimiento facial** (por ejemplo, **SFace** o **ArcFace**) o estimación de pose/expresión sobre la cara recortada.
3. **Ventaja:** Si no hay caras en escena, el tráfico USB es prácticamente cero y el i5 queda libre.

#### Arquitectura B: Doble Velocidad (Control Reactivo vs. Semántica)

Aplicando el mismo principio de canal dual de baja latencia de vuestro sistema *VisionPosDevice*, separas el bucle de control físico del análisis profundo:

* **Bucle Rápido en OpenMV (30+ FPS):** Mantiene el seguimiento del centroide `(cx, cy)` con un filtro $\alpha$-$\beta$ y mueve una torreta *Pan-Tilt* (si la conectas) sin sufrir retardos del USB ni del sistema operativo del portátil.
* **Bucle Profundo en el i5 (10–15 FPS asíncronos):** Un hilo secundario en Python lee los recortes periódicos de la cámara, identifica quién es cada persona (`ID: Usuario_1`) y actualiza las etiquetas en el HUD del monitor.

#### Arquitectura C: Comparador en Vivo ("TinyML en Chip vs. Deep Learning en CPU") — *Ideal para divulgación*

Si el objetivo es mostrar la diferencia entre arquitecturas de IA en una demostración:

* La OpenMV envía el fotograma en QVGA (`320x240`) junto con la detección calculada por su propio microcontrolador (`/rom/blazeface_front_128.tflite` o `HaarCascade`).
* Tu portátil i5 ejecuta en paralelo **YuNet** (`cv2.FaceDetectorYN`) sobre el mismo fotograma y pinta ambas cajas en el monitor con colores distintos (por ejemplo, **cian** para lo que ve el microchip y **magenta** para lo que ve la CPU del portátil), mostrando en tiempo real cómo varía la confianza y la estabilidad al girar la cabeza.

---

### 3. Claves Técnicas para Evitar Cuellos de Botella

* **Usa `pyb.USB_VCP()` en binario en lugar de `print()`:** Imprimir imágenes codificadas en Base64 por la consola serie estándar satura la CPU de la OpenMV. Empaqueta una cabecera binaria de 12 bytes (`ustruct.pack("<4sII", b"FACE", len(jpg), face_count)`) seguida de los bytes crudos del JPEG; el i5 lo decodifica con `cv2.imdecode` en menos de $1\text{ ms}$.
* **Aprovecha YuNet y SFace ya incluidos en tu `opencv-python`:** Sin instalar PyTorch ni dependencias pesadas, OpenCV incluye los modelos ONNX preentrenados **YuNet** (detección facial ultrarrápida con 5 puntos clave) y **SFace** (comparación de identidad mediante similitud coseno). En un i5 de 7.ª generación corren a **>40 FPS** en un solo hilo.
* **Fija el tamaño del búfer en el portátil:** Al leer el puerto serie en Python, vacía siempre los paquetes antiguos para procesar únicamente el último fotograma disponible y evitar que se acumule retardo visual (*lag*) en pantalla.

