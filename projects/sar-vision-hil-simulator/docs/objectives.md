# Objetivos del Sistema: Síntesis Autónoma de Visión Edge para Búsqueda y Rescate (SAR)

## 1. Misión Principal
Desarrollar un entorno autónomo de síntesis de código en bucle cerrado (*Hardware-in-the-Loop*) donde un Agente de IA diseñe, pruebe y optimice iterativamente un algoritmo de visión artificial en MicroPython para la cámara **OpenMV Cam H7 Plus**.

El objetivo visual es detectar, segmentar y rastrear de forma fiable un **objetivo pacífico de Búsqueda y Rescate (SAR)** —como un chaleco salvavidas de alta visibilidad, una balsa de rescate naranja internacional o una baliza de socorro— proyectado en una pantalla bajo condiciones ambientales extremas (humo denso, niebla, desenfoque óptico, baja iluminación y oclusión parcial por escombros).

---

## 2. Arquitectura en Dos Fases (Forja vs. Despliegue)

### Fase 1: Forja Autónoma (Laboratorio / Offline)
* **Bucle cerrado sin intervención humana:** El agente genera una hipótesis de código MicroPython, la ejecuta en la OpenMV Cam H7 Plus conectada por USB, captura la telemetría y los fotogramas resultantes, y compara las detecciones con la verdad terreno (*Ground Truth*) exacta proporcionada por el simulador SAR en pantalla.
* **Currículo Progresivo de Dificultad:** El agente debe superar 5 niveles crecientes de degradación sin perder el enganche (*lock-on*) del objetivo antes de dar por concluida la síntesis.

### Fase 2: Despliegue Standalone (27 Noviembre / Entorno Real)
* **Desconexión total del Agente:** Una vez alcanzado el criterio de parada, el mejor script generado (`deployed_main.py`) se graba en la memoria Flash de la OpenMV Cam H7 Plus como `main.py`.
* **Ejecución Autónoma en el Borde (*True Edge AI*):** La cámara opera de forma 100% independiente, determinista y sin conexión a red ni llamadas a LLMs, mostrando en tiempo real un HUD táctico de rescate sobre el flujo de vídeo.

---

## 3. Criterios Cuantitativos de Éxito (Función de Aptitud / Fitness)

Para que un algoritmo candidato sea promovido a producción (`deployed_main.py`), debe cumplir simultáneamente las siguientes métricas en el conjunto de validación de los 5 niveles:

| Métrica | Objetivo Mínimo | Objetivo Óptimo | Descripción |
| :--- | :--- | :--- | :--- |
| **Tasa de Detección (Recall)** | $\ge 85\%$ | $\ge 95\%$ | Porcentaje de fotogramas con objetivo presente donde es localizado. |
| **Precisión (IoU)** | $\ge 0.60$ | $\ge 0.78$ | Intersección sobre Unión entre la caja predicha y el *Ground Truth*. |
| **Error de Centroide** | $\le 10\text{ px}$ | $\le 4\text{ px}$ | Distancia euclídea media al centro real del objetivo (en QVGA $320\times240$). |
| **Falsos Positivos (FPR)** | $\le 3\%$ | $0\%$ | Detecciones erróneas cuando no hay objetivo o el humo cubre el $100\%$. |
| **Velocidad de Inferencia** | $\ge 25\text{ FPS}$ | $\ge 35\text{ FPS}$ | Tasa sostenida de procesamiento en la OpenMV Cam H7 Plus. |
| **Estabilidad de Memoria** | $0\text{ fallos}$ | $< 40\%\text{ heap}$ | Ausencia total de `MemoryError` tras 10.000 fotogramas continuos. |

---

## 4. Niveles Progresivos del Entorno SAR (Currículo de Entrenamiento)

1. **Nivel 1 — Escena Nominal:** Objetivo SAR (chaleco/balsa naranja/rojo de alto contraste) desplazándose sobre terreno boscoso o superficie marítima sintética con iluminación estable.
2. **Nivel 2 — Degradación Atmosférica (Humo y Niebla):** Superposición de capas dinámicas de humo translúcido en movimiento y variaciones globales de brillo/contraste.
3. **Nivel 3 — Degradación Óptica (Desenfoque y Ruido):** Aplicación de desenfoque gaussiano ($\sigma \in [1.5, 5.0]$) y ruido de sensor simulando vibración de dron o condensación en la lente.
4. **Nivel 4 — Oclusión Parcial y Distractores:** Cruce de ramas, escombros o sombras duras que tapan hasta el $50\%$ del objetivo, junto con objetos distractores de colores cálidos similares.
5. **Nivel 5 — Estrés Combinado SAR:** Combinación simultánea de humo denso (hasta $70\%$ opacidad), desenfoque moderado, movimiento errático y oclusiones intermitentes.
