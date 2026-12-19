# FACE-EDGE-FORGE Modular Base Firmware (OpenMV Cam H7 Plus)
# Detector: HaarCascade("frontalface") + ROI-guided kinematic tracker
#           + Motion-triggered Active 2x Sensor Zoom (AUTO_ZOOM / PTZ foveation)
# Contract: TELEMETRY:{"fps":...,"detected":...,"cx":...,"cy":...,"bbox":[x,y,w,h],"conf":...,"faces":[...],"mode":"wide"|"zoom","zoom":[wx,wy,320,240],"motion":[x,y,w,h]|null}

# [SECTION: INTRINSICS]
import sensor
import image
import time
import math
import gc

try:
    import ubinascii
except Exception:
    ubinascii = None

ROTATE_MODE = "180"  # "180" (320x240 inverted mount), "none", "ccw", "cw"
FRAMESIZE = "AUTO_ZOOM"  # "AUTO_ZOOM" (wide QVGA + motion-triggered 2x VGA zoom), "QVGA", "VGA_ZOOM", "HQVGA"
SEARCH_ROI = None  # None = full FOV; or 4-tuple (x, y, w, h)
LOCK_EXPOSURE = False  # False = continuous auto exposure/gain for real-world faces
EXPOSURE_US = 0  # >0 forces manual exposure_us
LOW_LIGHT_BOOST = True  # boost brightness/contrast when room mean gray < 45
BRIGHTNESS_LVL = 1
CONTRAST_LVL = 1
IMAGE_FILTER = "auto"  # "auto" (histeq when dark), "none", "histeq", "clahe", "gaussian"

STREAM_PREVIEW = False  # True emits FRAME:<w>:<h>:<mean>:<b64_jpeg>
PREVIEW_EVERY = 3
PREVIEW_QUALITY = 45
MAX_FRAMES = 0  # >0 exits cleanly after N frames (avoids async Ctrl-C USB-VCP lockups)
MAX_DURATION_MS = 0  # >0 exits cleanly after N ms (used for hands-free countdown preview)

sensor.reset()
sensor.set_pixformat(sensor.GRAYSCALE)
if FRAMESIZE == "HQVGA":
    sensor.set_framesize(sensor.HQVGA)
elif FRAMESIZE == "VGA_ZOOM":
    sensor.set_framesize(sensor.VGA)
    sensor.set_windowing((160, 120, 320, 240))
else:
    sensor.set_framesize(sensor.QVGA)

# Hardware orientation must be set BEFORE first snapshot (fw v4.0.1 grayscale stride rule)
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

sensor.skip_frames(time=1000)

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

# Firmware v4.0.1 rule: always read dimensions from snapshot(), never sensor.width()/height()
IMG_W = _init_img.width()
IMG_H = _init_img.height()
_ACTIVE_ROI = (0, 0, IMG_W, IMG_H) if SEARCH_ROI is None else SEARCH_ROI

# [SECTION: EXTRINSICS]
def pixel_to_cm(u, v):
    """Identity fallback when floor/plane extrinsics are not active."""
    return float(u), float(v)

# [SECTION: VISION_CORE]
HAAR_STAGES = 22
HAAR_THRESHOLD = 0.55
SCAN_SCALE = 1.29
TRACK_SCALE = 1.22
RESCAN_INTERVAL = 12
CONFIRM_FRAMES = 2
MAX_COAST_FRAMES = 4
MIN_FACE_PX = 24
SMOOTH_ALPHA = 0.55

# Motion-triggered active 2x sensor zoom (enabled when FRAMESIZE == "AUTO_ZOOM")
ACTIVE_ZOOM = (FRAMESIZE == "AUTO_ZOOM") and (ROTATE_MODE in ("180", "none"))
MOTION_THRESH = 48  # diff threshold after histeq + mean(1) (filters ISO 23.8dB noise)
MOTION_MIN_PX = 280  # min moving pixels (merged blob) to trigger zoom
MOTION_MAX_FRAC = 0.65  # reject global exposure/light flashes
MOTION_CONFIRM = 2  # consecutive motion frames required before switching to 2x VGA zoom
ZOOM_HOLD_FRAMES = 26  # stay in zoom ~1s searching for a face before returning to wide
ZOOM_PAN_MARGIN = 46  # re-center VGA window when tracked face nears zoom edge

face_cascade = image.HaarCascade("frontalface", stages=HAAR_STAGES)

# Pre-allocate SDRAM buffers OUTSIDE while True (0 MemoryError)
prev_fb = None
diff_fb = None
if ACTIVE_ZOOM:
    prev_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.GRAYSCALE)
    diff_fb = sensor.alloc_extra_fb(IMG_W, IMG_H, sensor.GRAYSCALE)

_auto_histeq = _init_img.get_statistics(roi=_ACTIVE_ROI).mean() < 55
if ACTIVE_ZOOM and prev_fb is not None:
    if IMAGE_FILTER == "histeq" or (IMAGE_FILTER == "auto" and _auto_histeq):
        _init_img.histeq(adaptive=False)
    prev_fb.replace(_init_img)

track_active = False
track_hits = 0
track_misses = 0
track_x = 0.0
track_y = 0.0
track_w = 0.0
track_h = 0.0
track_vx = 0.0
track_vy = 0.0

zoom_active = (FRAMESIZE == "VGA_ZOOM")
zoom_wx = 160 if zoom_active else 0
zoom_wy = 120 if zoom_active else 0
zoom_no_face = 0
motion_hits = 0
wide_warmup = 2  # ignore first 2 frames after switching back to wide

clock = time.clock()
frame_count = 0
_t_loop_start = time.ticks_ms()


def _clamp_roi(x, y, w, h, bounds):
    bx, by, bw, bh = bounds
    x0 = max(bx, int(x))
    y0 = max(by, int(y))
    x1 = min(bx + bw, int(x + w))
    y1 = min(by + bh, int(y + h))
    rw = x1 - x0
    rh = y1 - y0
    if rw < 48 or rh < 48:
        return bounds
    return (x0, y0, rw, rh)


def _score_face(rect, pred_cx, pred_cy, has_pred):
    x, y, w, h = rect
    area = float(w * h)
    cx = x + w * 0.5
    cy = y + h * 0.5
    score = area
    if has_pred:
        dx = cx - pred_cx
        dy = cy - pred_cy
        dist_sq = dx * dx + dy * dy
        score *= 1.0 + 1.2 / (1.0 + dist_sq * 0.0015)
    return score


def _face_conf(rect, has_pred, pred_cx, pred_cy):
    x, y, w, h = rect
    size_term = min(1.0, (w * h) / 3600.0)
    base = 0.65 + 0.30 * size_term
    if has_pred:
        cx = x + w * 0.5
        cy = y + h * 0.5
        d = math.sqrt((cx - pred_cx) * (cx - pred_cx) + (cy - pred_cy) * (cy - pred_cy))
        if d < 35.0:
            base = min(0.99, base + 0.08)
    return base


def _reset_track():
    global track_active, track_hits, track_misses, track_vx, track_vy
    track_active = False
    track_hits = 0
    track_misses = 0
    track_vx = 0.0
    track_vy = 0.0


def _enter_zoom(wx, wy):
    global zoom_active, zoom_wx, zoom_wy, zoom_no_face, motion_hits
    wx = max(0, min(320, int(wx))) & ~1
    wy = max(0, min(240, int(wy))) & ~1
    if not zoom_active:
        sensor.set_framesize(sensor.VGA)
    sensor.set_windowing((wx, wy, 320, 240))
    sensor.skip_frames(n=2)
    zoom_active = True
    zoom_wx = wx
    zoom_wy = wy
    zoom_no_face = 0
    motion_hits = 0
    _reset_track()


def _exit_zoom():
    global zoom_active, zoom_wx, zoom_wy, zoom_no_face, motion_hits, wide_warmup
    sensor.set_framesize(sensor.QVGA)
    sensor.skip_frames(n=2)
    zoom_active = False
    zoom_wx = 0
    zoom_wy = 0
    zoom_no_face = 0
    motion_hits = 0
    wide_warmup = 2
    _reset_track()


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
    elif IMAGE_FILTER == "gaussian":
        img.gaussian(1)

    has_pred = track_active or track_hits > 0
    pred_cx = (track_x + track_w * 0.5) + track_vx
    pred_cy = (track_y + track_h * 0.5) + track_vy

    # 2-tier ROI-guided fast tracking with periodic full-frame refresh
    use_roi = track_active and track_misses <= 1 and (frame_count % RESCAN_INTERVAL != 0)
    if use_roi:
        pad_frac = 0.38 if track_misses == 0 else 0.65
        roi_scale = TRACK_SCALE if track_misses == 0 else 1.22
        pad_w = max(24, int(track_w * pad_frac))
        pad_h = max(24, int(track_h * pad_frac))
        search_box = _clamp_roi(
            pred_cx - track_w * 0.5 - pad_w,
            pred_cy - track_h * 0.5 - pad_h,
            track_w + 2 * pad_w,
            track_h + 2 * pad_h,
            _ACTIVE_ROI,
        )
        raw_faces = img.find_features(
            face_cascade,
            threshold=HAAR_THRESHOLD,
            scale_factor=roi_scale,
            roi=search_box,
        )
    else:
        raw_faces = img.find_features(
            face_cascade,
            threshold=HAAR_THRESHOLD,
            scale_factor=SCAN_SCALE,
            roi=_ACTIVE_ROI,
        )

    valid_faces = [
        r for r in raw_faces
        if r[2] >= MIN_FACE_PX and r[3] >= MIN_FACE_PX
    ]

    fps = clock.fps()
    mode_str = "zoom" if zoom_active else "wide"
    zoom_json = "[%d,%d,320,240]" % (zoom_wx, zoom_wy) if zoom_active else "null"
    motion_rect = None
    pending_zoom = None
    pending_exit_zoom = False

    if valid_faces:
        best = max(valid_faces, key=lambda r: _score_face(r, pred_cx, pred_cy, has_pred))
        bx, by, bw, bh = best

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
            track_x = float(bx)
            track_y = float(by)
            track_w = float(bw)
            track_h = float(bh)
            track_vx = 0.0
            track_vy = 0.0

        track_hits += 1
        track_misses = 0
        zoom_no_face = 0
        motion_hits = 0
        if track_hits >= CONFIRM_FRAMES:
            track_active = True

        if ACTIVE_ZOOM and not zoom_active and prev_fb is not None:
            prev_fb.replace(img)

        faces_items = []
        for r in valid_faces:
            c = _face_conf(r, has_pred, pred_cx, pred_cy)
            faces_items.append("[%d,%d,%d,%d,%.2f]" % (r[0], r[1], r[2], r[3], c))
            img.draw_rectangle(r, color=255, thickness=1)

        if track_active:
            sx = int(round(track_x))
            sy = int(round(track_y))
            sw = int(round(track_w))
            sh = int(round(track_h))
            cx = sx + sw // 2
            cy = sy + sh // 2
            conf = _face_conf(best, has_pred, pred_cx, pred_cy)

            img.draw_rectangle(sx, sy, sw, sh, color=255, thickness=2)
            img.draw_cross(cx, cy, color=255, size=5)
            lbl = "ZOOM FACE x%d | %.1f FPS" if zoom_active else "FACE x%d | %.1f FPS"
            img.draw_string(4, 4, lbl % (len(valid_faces), fps), color=255)
            print(
                'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f,"faces":[%s],"mode":"%s","zoom":%s,"motion":null}'
                % (fps, cx, cy, sx, sy, sw, sh, conf, ",".join(faces_items), mode_str, zoom_json)
            )

            # Auto-pan VGA window if tracked face approaches edge of 2x zoom view
            if ACTIVE_ZOOM and zoom_active:
                if (
                    cx < ZOOM_PAN_MARGIN
                    or cx > (IMG_W - ZOOM_PAN_MARGIN)
                    or cy < ZOOM_PAN_MARGIN
                    or cy > (IMG_H - ZOOM_PAN_MARGIN)
                ):
                    nwx = max(0, min(320, zoom_wx + cx - 160)) & ~1
                    nwy = max(0, min(240, zoom_wy + cy - 120)) & ~1
                    if abs(nwx - zoom_wx) >= 20 or abs(nwy - zoom_wy) >= 20:
                        pending_zoom = (nwx, nwy)
        else:
            img.draw_string(4, 4, "CONFIRMING | %.1f FPS" % fps, color=200)
            print(
                'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0,"faces":[],"mode":"%s","zoom":%s,"motion":null}'
                % (fps, mode_str, zoom_json)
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
        img.draw_string(4, 4, "COAST | %.1f FPS" % fps, color=180)
        print(
            'TELEMETRY:{"fps":%.2f,"detected":true,"cx":%d,"cy":%d,"bbox":[%d,%d,%d,%d],"conf":%.3f,"faces":[[%d,%d,%d,%d,%.2f]],"mode":"%s","zoom":%s,"motion":null}'
            % (fps, cx, cy, sx, sy, sw, sh, conf, sx, sy, sw, sh, conf, mode_str, zoom_json)
        )
    else:
        _reset_track()
        if ACTIVE_ZOOM:
            if zoom_active:
                zoom_no_face += 1
                if zoom_no_face >= ZOOM_HOLD_FRAMES:
                    pending_exit_zoom = True
            elif prev_fb is not None and diff_fb is not None:
                if wide_warmup > 0:
                    prev_fb.replace(img)
                    wide_warmup -= 1
                else:
                    diff_fb.replace(img)
                    diff_fb.difference(prev_fb)
                    diff_fb.mean(1)
                    prev_fb.replace(img)
                    m_blobs = diff_fb.find_blobs(
                        [(MOTION_THRESH, 255)],
                        roi=_ACTIVE_ROI,
                        x_stride=4,
                        y_stride=4,
                        pixels_threshold=MOTION_MIN_PX,
                        area_threshold=MOTION_MIN_PX,
                        merge=True,
                        margin=20,
                    )
                    max_area = int(IMG_W * IMG_H * MOTION_MAX_FRAC)
                    m_valid = [b for b in m_blobs if b.w() * b.h() < max_area]
                    if m_valid:
                        mb = max(m_valid, key=lambda b: b.pixels())
                        motion_rect = mb.rect()
                        motion_hits += 1
                        img.draw_rectangle(motion_rect, color=200, thickness=1)
                        if motion_hits >= MOTION_CONFIRM:
                            # Bias zoom window toward upper third of moving silhouette (head region)
                            mcx = mb.cx()
                            mcy = mb.y() + int(mb.h() * 0.35)
                            pending_zoom = ((mcx * 2) - 160, (mcy * 2) - 120)
                    else:
                        motion_hits = 0

        m_json = (
            "[%d,%d,%d,%d]" % (motion_rect[0], motion_rect[1], motion_rect[2], motion_rect[3])
            if motion_rect is not None
            else "null"
        )
        hud_tag = "ZOOM SCAN | %.1f FPS" if zoom_active else ("MOTION! | %.1f FPS" if motion_rect else "SCANNING | %.1f FPS")
        img.draw_string(4, 4, hud_tag % fps, color=255)
        print(
            'TELEMETRY:{"fps":%.2f,"detected":false,"cx":-1,"cy":-1,"bbox":[0,0,0,0],"conf":0.0,"faces":[],"mode":"%s","zoom":%s,"motion":%s}'
            % (fps, mode_str, zoom_json, m_json)
        )

    if STREAM_PREVIEW and ubinascii is not None and (frame_count % PREVIEW_EVERY == 0):
        st = img.get_statistics(roi=_ACTIVE_ROI)
        b64 = ubinascii.b2a_base64(img.compressed(quality=PREVIEW_QUALITY)).decode().replace("\n", "")
        print("FRAME:%d:%d:%d:%s" % (img.width(), img.height(), st.mean(), b64))

    # Perform sensor mode / window switches AFTER emitting preview & telemetry for current frame
    if pending_zoom is not None:
        _enter_zoom(pending_zoom[0], pending_zoom[1])
    elif pending_exit_zoom:
        _exit_zoom()

    frame_count += 1
    if frame_count % 100 == 0:
        gc.collect()
    if MAX_FRAMES > 0 and frame_count >= MAX_FRAMES:
        break
    if MAX_DURATION_MS > 0 and time.ticks_diff(time.ticks_ms(), _t_loop_start) >= MAX_DURATION_MS:
        break
