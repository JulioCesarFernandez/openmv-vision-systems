# FOV framing calibration script for the OpenMV Cam H7 Plus (90° rotated mount).
#
# - Applies the same orientation correction as base_template.py
#   (transpose + hmirror/vflip -> 240x320 portrait canvas).
# - Detects AprilTags TAG36H11 with IDs 0..3 and, every frame, emits:
#       CALIB:{"width":240,"height":320,"fps":12.3,"rot_cw":true,"frame":17,
#              "tags":{"0":[28,35],...},"corners":{"0":[[x,y],[x,y],[x,y],[x,y]],...}}
#   ("tags" follows the contract in docs/context.md; "fps", "corners" and the
#    other fields are optional extensions the host uses for the homography.)
# - Optionally (PREVIEW_EVERY > 0) emits a JPEG thumbnail as base64:
#       FRAME:<base64 jpeg>
#   so the host can show what the camera sees without the OpenMV IDE.
#
# The host (evaluation/camera_fov_calibrator.py) rewrites the constants
# ROTATE_90_CW / PREVIEW_EVERY / PREVIEW_QUALITY before running it through the
# raw REPL. It can also be run directly from the OpenMV IDE.

import sensor
import image
import time
import gc

try:
    import ubinascii as binascii
except ImportError:
    import binascii

ROTATE_90_CW = True      # True = 90° clockwise mount, False = counter-clockwise
ROTATE_MODE = None       # Optional override: "cw", "ccw", or "none" (landscape)
USE_RGB565 = False       # False = GRAYSCALE (faster for tags), True = RGB565 (color preview)
FIND_TAGS = True         # True = detect TAG36H11 and emit CALIB:, False = preview only
PREVIEW_EVERY = 3        # send a JPEG every N frames (0 = disabled)
PREVIEW_QUALITY = 35     # preview JPEG quality (bandwidth vs. sharpness)
EXPOSURE_US = 0          # 0 = auto (with LOW_LIGHT_BOOST if dark), >0 = manual us
LOW_LIGHT_BOOST = True   # boost exposure_us automatically when L_mean < 26
BRIGHTNESS_LVL = 1       # OV5640 hardware brightness (-3..3)
IMAGE_FILTER = "none"    # "none", "clahe", "mean", "gaussian"
VALID_IDS = (0, 1, 2, 3)

sensor.reset()
sensor.set_pixformat(sensor.RGB565 if USE_RGB565 else sensor.GRAYSCALE)
sensor.set_framesize(sensor.QVGA)       # 320x240 -> transposed to 240x320 if enabled

_mode = ROTATE_MODE if ROTATE_MODE is not None else ("cw" if ROTATE_90_CW else "ccw")
if _mode == "cw":
    sensor.set_transpose(True)
    sensor.set_hmirror(True)
elif _mode == "ccw":
    sensor.set_transpose(True)
    sensor.set_vflip(True)
else:
    sensor.set_transpose(False)

try:
    sensor.set_brightness(BRIGHTNESS_LVL)
except Exception:
    pass

sensor.skip_frames(time=1500)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

img = sensor.snapshot()
if EXPOSURE_US > 0:
    try:
        sensor.set_auto_exposure(False, exposure_us=EXPOSURE_US)
        sensor.skip_frames(n=3)
        img = sensor.snapshot()
    except Exception:
        pass
elif LOW_LIGHT_BOOST:
    try:
        _lm = img.get_statistics().l_mean()
        if _lm < 26:
            _ce = sensor.get_exposure_us()
            _te = min(240000, max(160000, int(_ce * (28.0 / max(6.0, _lm)))))
            sensor.set_auto_exposure(False, exposure_us=_te)
            sensor.skip_frames(n=3)
            img = sensor.snapshot()
    except Exception:
        pass
IMG_W = img.width()
IMG_H = img.height()

try:
    import omv
    _fw = omv.version_string()
    _board = omv.board_type()
except Exception:
    _fw = "?"
    _board = "?"
try:
    _sid = sensor.get_id()
except Exception:
    _sid = -1

print('INFO:{"fw":"%s","board":"%s","sensor_id":%d,"width":%d,"height":%d,"rot_cw":%s}'
      % (_fw, _board, _sid, IMG_W, IMG_H, "true" if ROTATE_90_CW else "false"))

_rot_json = "true" if ROTATE_90_CW else "false"
_preview_ok = PREVIEW_EVERY > 0


def jpeg_bytes(src):
    # Compatible with recent (to_jpeg) and older (compressed) firmware.
    try:
        j = src.to_jpeg(quality=PREVIEW_QUALITY, copy=True)
    except AttributeError:
        j = src.compressed(quality=PREVIEW_QUALITY)
    return j.bytearray()


clock = time.clock()
frame = 0

while True:
    clock.tick()
    img = sensor.snapshot()
    if IMAGE_FILTER == "clahe":
        img.histeq(adaptive=True, clip_limit=2.5)
    elif IMAGE_FILTER == "mean":
        img.mean(1)
    elif IMAGE_FILTER == "gaussian":
        img.gaussian(1)
    best = {}
    if FIND_TAGS:
        tags = img.find_apriltags(families=image.TAG36H11)

        # For each ID keep the largest detection (ignore spurious small copies)
        for t in tags:
            tid = t.id()
            if tid not in VALID_IDS:
                continue
            area = t.w() * t.h()
            if tid not in best or area > best[tid][0]:
                best[tid] = (area, t)

    fps = clock.fps()
    if FIND_TAGS:
        centers = []
        corners = []
        for tid in best:
            t = best[tid][1]
            centers.append('"%d":[%d,%d]' % (tid, t.cx(), t.cy()))
            c = t.corners()
            corners.append('"%d":[[%d,%d],[%d,%d],[%d,%d],[%d,%d]]' % (
                tid, c[0][0], c[0][1], c[1][0], c[1][1],
                c[2][0], c[2][1], c[3][0], c[3][1]))

        print('CALIB:{"width":%d,"height":%d,"fps":%.2f,"rot_cw":%s,"frame":%d,"tags":{%s},"corners":{%s}}'
              % (IMG_W, IMG_H, fps, _rot_json, frame, ",".join(centers), ",".join(corners)))

        # Local overlay (visible in the preview and in the OpenMV IDE)
        _col = (255, 255, 255) if USE_RGB565 else 255
        _ccol = (0, 0, 0) if USE_RGB565 else 0
        for tid in best:
            t = best[tid][1]
            img.draw_rectangle(t.rect(), color=_col, thickness=2)
            img.draw_cross(t.cx(), t.cy(), color=_ccol, size=5)
            img.draw_string(t.x() + 2, t.y() + 2, str(tid), color=_col, scale=2)

    if _preview_ok and frame % PREVIEW_EVERY == 0:
        try:
            b64 = binascii.b2a_base64(jpeg_bytes(img))
            print("FRAME:" + b64.decode().strip())
        except Exception as e:
            _preview_ok = False
            print('PREVIEW_ERR:%s' % e)

    frame += 1
    if frame % 30 == 0:
        gc.collect()
