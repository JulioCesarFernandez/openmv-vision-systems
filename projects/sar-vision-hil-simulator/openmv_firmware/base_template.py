# Plantilla base (Individuo 0) para OpenMV Cam H7 Plus (Montaje rotado 90°)

import sensor
import image
import time
import gc

# Configuración de orientación física (True = 90° horario, False = 90° antihorario)
ROTATE_90_CW = True

sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)  # 320x240 -> al transponer pasa a 240x320

# Corrección de rotación de 90 grados por hardware
sensor.set_transpose(True)
if ROTATE_90_CW:
    sensor.set_hmirror(True)
else:
    sensor.set_vflip(True)

sensor.skip_frames(time=1500)

# Bloqueo óptico frente al monitor
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

_init_img = sensor.snapshot()
IMG_W = _init_img.width()   # 240 (in fw 4.0.1 sensor.width() still returns 320 after transpose)
IMG_H = _init_img.height()  # 320

# Buffer auxiliar en SDRAM (32 MB disponibles en H7 Plus)
temporal_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.RGB565)
temporal_fb.replace(_init_img)

# Umbrales LAB iniciales para naranja/rojo internacional SAR
SAR_THRESHOLDS = [(25, 85, 25, 127, 15, 127)]

clock = time.clock()
frame_count = 0

while True:
    clock.tick()
    img = sensor.snapshot()

    # Suavizado temporal ligero para mitigar humo dinámico
    img.blend(temporal_fb, alpha=180)
    temporal_fb.replace(img)

    blobs = img.find_blobs(
        SAR_THRESHOLDS,
        pixels_threshold=35,
        area_threshold=35,
        merge=True,
        margin=5,
    )

    fps = clock.fps()

    if blobs:
        best = max(blobs, key=lambda b: b.pixels())
        cx, cy = best.cx(), best.cy()
        x, y, w, h = best.rect()
        conf = min(1.0, best.density() * 1.2)

        img.draw_rectangle(x, y, w, h, color=(0, 255, 0), thickness=2)
        img.draw_cross(cx, cy, color=(0, 255, 0), size=6)
        img.draw_string(4, 4, "SAR LOCK | FPS: %.1f" % fps, color=(0, 255, 0))

        print(
            'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f}'
            % (fps, cx, cy, x, y, w, h, conf)
        )
    else:
        img.draw_string(4, 4, "SCANNING | FPS: %.1f" % fps, color=(255, 60, 60))
        print(
            'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0}'
            % fps
        )

    frame_count += 1
    if frame_count % 100 == 0:
        gc.collect()
