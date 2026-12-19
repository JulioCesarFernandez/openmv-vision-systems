# FACE-EDGE-FORGE Hito 4 Firmware — FOMO int8 .tflite (OpenMV Cam H7 Plus)
# Model: /fomo_face.tflite (96x96x1 GRAYSCALE -> 12x12x2 [background, face]) via tf.segment()
# Contract: TELEMETRY:{"fps":...,"detected":...,"cx":...,"cy":...,"bbox":[x,y,w,h],"conf":...,"faces":[...],"mode":"fomo","zoom":null,"motion":null}

# [SECTION: INTRINSICS]
import sensor
import image
import time
import math
import gc
import tf

try:
    import ubinascii
except Exception:
    ubinascii = None

ROTATE_MODE = "180"  # "180" (320x240 inverted mount), "none", "ccw", "cw"
FRAMESIZE = "QVGA"  # "QVGA" (320x240), "HQVGA" (240x160), or "VGA_ZOOM"
SEARCH_ROI = None
LOCK_EXPOSURE = False
EXPOSURE_US = 0
LOW_LIGHT_BOOST = True
BRIGHTNESS_LVL = 1
CONTRAST_LVL = 1
IMAGE_FILTER = "auto"  # "auto" (histeq when dark), "none", "histeq", "clahe"

STREAM_PREVIEW = False
PREVIEW_EVERY = 3
PREVIEW_QUALITY = 45
MAX_FRAMES = 0  # >0 exits cleanly after N frames (avoids async Ctrl-C USB-VCP lockups)
MAX_DURATION_MS = 0  # >0 exits cleanly after N ms (used for hands-free countdown preview)

MODEL_PATH = "/fomo_face.tflite"
GRID_W = 12
GRID_H = 12
ACQUIRE_THRESH = 0.55  # V3 CE+HardNeg model: POS p10=0.859, med=0.960 vs NEG max=0.191!
TRACK_THRESH = 0.42  # hysteresis floor once locked (still >2x above worst negative 0.191)
CONFIRM_FRAMES = 2
MAX_COAST_FRAMES = 3
SMOOTH_ALPHA = 0.55

sensor.reset()
sensor.set_pixformat(sensor.GRAYSCALE)
if FRAMESIZE == "HQVGA":
    sensor.set_framesize(sensor.HQVGA)
elif FRAMESIZE == "VGA_ZOOM":
    sensor.set_framesize(sensor.VGA)
    sensor.set_windowing((160, 120, 320, 240))
else:
    sensor.set_framesize(sensor.QVGA)

if ROTATE_MODE == "cw":
    sensor.set_transpose(True)
    sensor.set_hmirror(True)
    sensor.set_vflip(False)
elif ROTATE_MODE == "ccw":
    sensor.set_transpose(True)
    sensor.set_hmirror(False)
    sensor.set_vflip(True)
elif ROTATE_MODE == "180":
    sensor.set_transpose(False)
    sensor.set_hmirror(True)
    sensor.set_vflip(True)
else:
    sensor.set_transpose(False)
    sensor.set_hmirror(False)
    sensor.set_vflip(False)

try:
    sensor.set_contrast(CONTRAST_LVL)
    sensor.set_brightness(BRIGHTNESS_LVL)
except Exception:
    pass

sensor.skip_frames(time=900)
if LOCK_EXPOSURE:
    sensor.set_auto_gain(False)
    sensor.set_auto_whitebal(False)

_init_img = sensor.snapshot()
if EXPOSURE_US > 0:
    try:
        sensor.set_auto_exposure(False, exposure_us=EXPOSURE_US)
        sensor.skip_frames(n=3)
        _init_img = sensor.snapshot()
    except Exception:
        pass
elif LOW_LIGHT_BOOST:
    try:
        _gm = _init_img.get_statistics().mean()
        if _gm < 45:
            sensor.set_brightness(2)
            sensor.set_contrast(2)
            sensor.skip_frames(n=4)
            _init_img = sensor.snapshot()
    except Exception:
        pass

IMG_W = _init_img.width()
IMG_H = _init_img.height()
_ACTIVE_ROI = (0, 0, IMG_W, IMG_H) if SEARCH_ROI is None else SEARCH_ROI
_auto_histeq = _init_img.get_statistics(roi=_ACTIVE_ROI).mean() < 55

# [SECTION: VISION_CORE]
gc.collect()
try:
    tf.free_from_fb()
except Exception:
    pass
net = tf.load(MODEL_PATH, load_to_fb=True)

track_active = False
track_hits = 0
track_misses = 0
track_x = 0.0
track_y = 0.0
track_w = 0.0
track_h = 0.0
track_vx = 0.0
track_vy = 0.0

clock = time.clock()
frame_count = 0
_t_loop_start = time.ticks_ms()

try:
    while True:
        clock.tick()
        img = sensor.snapshot()

        if IMAGE_FILTER == "auto":
            if frame_count % 15 == 0:
                _auto_histeq = img.get_statistics(roi=_ACTIVE_ROI).mean() < 55
            if _auto_histeq:
                img.histeq(adaptive=False)
        elif IMAGE_FILTER == "clahe":
            img.histeq(adaptive=True, clip_limit=4.5)
        elif IMAGE_FILTER == "histeq":
            img.histeq(adaptive=False)

        # Run FOMO int8 model via net.classify (output = flat [1, 1, 1, 288] = 12x12x2 softmax)
        # Bypasses the OpenMV fw v4.0.1 tf.segment() bug with zero extra heap image allocations.
        res = net.classify(img, roi=_ACTIVE_ROI)
        vals = res[0].output()
        sx_grid = IMG_W / float(GRID_W)
        sy_grid = IMG_H / float(GRID_H)

        # Extract connected positive cells on the 12x12 face probability grid using hysteresis
        cur_thresh = TRACK_THRESH if track_active else ACQUIRE_THRESH
        active_cells = []
        for idx_c in range(GRID_W * GRID_H):
            p = vals[idx_c * 2 + 1]
            if p >= cur_thresh:
                active_cells.append((idx_c % GRID_W, idx_c // GRID_W, p))

        valid_faces = []
        visited = [False] * len(active_cells)
        for i in range(len(active_cells)):
            if visited[i]:
                continue
            # Simple 8-connected BFS cluster on small list (usually 1..6 cells)
            stack = [i]
            visited[i] = True
            w_sum = 0.0
            wx_sum = 0.0
            wy_sum = 0.0
            max_p = 0.0
            min_gx = max_gx = active_cells[i][0]
            min_gy = max_gy = active_cells[i][1]
            while stack:
                cur = stack.pop()
                gx, gy, gp = active_cells[cur]
                w_sum += gp
                wx_sum += (gx + 0.5) * gp
                wy_sum += (gy + 0.5) * gp
                if gp > max_p:
                    max_p = gp
                if gx < min_gx:
                    min_gx = gx
                if gx > max_gx:
                    max_gx = gx
                if gy < min_gy:
                    min_gy = gy
                if gy > max_gy:
                    max_gy = gy
                for j in range(len(active_cells)):
                    if not visited[j]:
                        ox, oy, _ = active_cells[j]
                        if abs(ox - gx) <= 1 and abs(oy - gy) <= 1:
                            visited[j] = True
                            stack.append(j)
            cx_px = int((wx_sum / w_sum) * sx_grid)
            cy_px = int((wy_sum / w_sum) * sy_grid)
            span_x = (max_gx - min_gx + 1)
            span_y = (max_gy - min_gy + 1)
            bw_px = max(42, int((span_x + 1.1) * sx_grid))
            bh_px = max(46, int((span_y + 1.3) * sy_grid))
            x0 = max(0, min(IMG_W - bw_px, cx_px - bw_px // 2))
            y0 = max(0, min(IMG_H - bh_px, cy_px - bh_px // 2))
            valid_faces.append((x0, y0, bw_px, bh_px, min(0.99, max_p), cx_px, cy_px))

        fps = clock.fps()
        has_pred = track_active or track_hits > 0
        pred_cx = (track_x + track_w * 0.5) + track_vx
        pred_cy = (track_y + track_h * 0.5) + track_vy

        if valid_faces:
            def _score(item):
                _, _, _, _, c, fcx, fcy = item
                sc = c
                if has_pred:
                    dx = fcx - pred_cx
                    dy = fcy - pred_cy
                    sc *= 1.0 + 0.8 / (1.0 + (dx * dx + dy * dy) * 0.001)
                return sc

            best = max(valid_faces, key=_score)
            bx, by, bw, bh, bconf, _, _ = best

            if has_pred:
                prev_cx = track_x + track_w * 0.5
                prev_cy = track_y + track_h * 0.5
                new_cx = bx + bw * 0.5
                new_cy = by + bh * 0.5
                track_vx = 0.5 * track_vx + 0.5 * (new_cx - prev_cx)
                track_vy = 0.5 * track_vy + 0.5 * (new_cy - prev_cy)
                a = SMOOTH_ALPHA
                track_x = a * bx + (1.0 - a) * track_x
                track_y = a * by + (1.0 - a) * track_y
                track_w = a * bw + (1.0 - a) * track_w
                track_h = a * bh + (1.0 - a) * track_h
            else:
                track_x, track_y, track_w, track_h = float(bx), float(by), float(bw), float(bh)
                track_vx = 0.0
                track_vy = 0.0

            track_hits += 1
            track_misses = 0
            if track_hits >= CONFIRM_FRAMES:
                track_active = True

            faces_items = []
            for f in valid_faces:
                faces_items.append("[%d,%d,%d,%d,%.2f]" % (f[0], f[1], f[2], f[3], f[4]))
                img.draw_circle(f[5], f[6], 8, color=255, thickness=1)

            if track_active:
                sx = int(round(track_x))
                sy = int(round(track_y))
                sw = int(round(track_w))
                sh = int(round(track_h))
                cx = sx + sw // 2
                cy = sy + sh // 2
                img.draw_rectangle(sx, sy, sw, sh, color=255, thickness=2)
                img.draw_cross(cx, cy, color=255, size=5)
                img.draw_string(4, 4, "FOMO x%d (%.2f) | %.1f FPS" % (len(valid_faces), bconf, fps), color=255)
                print(
                    'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f,"faces":[%s],"mode":"fomo","zoom":null,"motion":null}'
                    % (fps, cx, cy, sx, sy, sw, sh, bconf, ",".join(faces_items))
                )
            else:
                img.draw_string(4, 4, "FOMO CONFIRMING | %.1f FPS" % fps, color=200)
                print(
                    'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0,"faces":[],"mode":"fomo","zoom":null,"motion":null}'
                    % fps
                )
        elif track_active and track_misses < MAX_COAST_FRAMES:
            track_misses += 1
            track_x += track_vx * 0.5
            track_y += track_vy * 0.5
            track_vx *= 0.6
            track_vy *= 0.6
            sx = max(0, min(IMG_W - 1, int(round(track_x))))
            sy = max(0, min(IMG_H - 1, int(round(track_y))))
            sw = max(1, min(IMG_W - sx, int(round(track_w))))
            sh = max(1, min(IMG_H - sy, int(round(track_h))))
            cx = sx + sw // 2
            cy = sy + sh // 2
            conf = max(0.35, 0.70 - 0.15 * track_misses)
            img.draw_rectangle(sx, sy, sw, sh, color=180, thickness=1)
            img.draw_string(4, 4, "FOMO COAST | %.1f FPS" % fps, color=180)
            print(
                'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f,"faces":[[%d,%d,%d,%d,%.2f]],"mode":"fomo","zoom":null,"motion":null}'
                % (fps, cx, cy, sx, sy, sw, sh, conf, sx, sy, sw, sh, conf)
            )
        else:
            track_active = False
            track_hits = 0
            track_misses = 0
            track_vx = 0.0
            track_vy = 0.0
            img.draw_string(4, 4, "FOMO SCAN | %.1f FPS" % fps, color=255)
            print(
                'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0,"faces":[],"mode":"fomo","zoom":null,"motion":null}'
                % fps
            )

        if STREAM_PREVIEW and ubinascii is not None and (frame_count % PREVIEW_EVERY == 0):
            st = img.get_statistics(roi=_ACTIVE_ROI)
            b64 = ubinascii.b2a_base64(img.compressed(quality=PREVIEW_QUALITY)).decode().replace("\n", "")
            print("FRAME:%d:%d:%d:%s" % (img.width(), img.height(), st.mean(), b64))

        frame_count += 1
        if frame_count % 100 == 0:
            gc.collect()
        if MAX_FRAMES > 0 and frame_count >= MAX_FRAMES:
            break
        if MAX_DURATION_MS > 0 and time.ticks_diff(time.ticks_ms(), _t_loop_start) >= MAX_DURATION_MS:
            break
finally:
    try:
        tf.free_from_fb()
    except Exception:
        pass
