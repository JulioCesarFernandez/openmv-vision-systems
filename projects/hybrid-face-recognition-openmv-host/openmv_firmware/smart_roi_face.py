# OpenMV Cam H7 Plus — Architecture A: Smart ROI Offloading + Live ISP Control (fw v4.0.1)
# - Runs HaarCascade frontal face detection on-chip and streams ONLY JPEG face crops
#   over binary pyb.USB_VCP() (FROI v2 protocol, 38-byte header).
# - Accepts live Host->H7 commands over USB VCP (SET:KEY=VAL\n) to tune orientation,
#   OV5640 hardware exposure/gain/AWB/brightness/contrast/saturation, H7 filters, and
#   Haar thresholds without restarting the script.

import gc
import image
import pyb
import sensor
import time
import ustruct

# ---- Default tunable constants (patchable via patch_constants or live SET: cmds) ----
ORIENTATION = "cw90"         # "cw90" (upright vertical), "ccw90", "landscape", "flip180"
HAAR_STAGES = 25             # 1..25
HAAR_THRESHOLD = 0.72        # Higher = fewer false positives
HAAR_SCALE = 1.25            # Pyramid scale step
ROI_PAD_RATIO = 0.28         # Extra padding around Haar box for YuNet 5-point landmarks
ROI_JPEG_QUALITY = 78        # JPEG quality for face crops
PREVIEW_JPEG_QUALITY = 42    # JPEG quality for optional overview preview
MAX_FACES = 3                # Max faces streamed per frame
HEARTBEAT_EVERY_N = 15       # Send 38-byte binary heartbeat every N idle frames
PREVIEW_EVERY_N = 0          # 0 = pure Architecture A (zero idle image traffic)
WARMUP_MS = 600

# OV5640 hardware ISP defaults (0 CPU cost)
AUTO_EXPOSURE = True
MANUAL_EXP_US = 20000
AUTO_GAIN = True
MANUAL_GAIN_DB = 6.0
AUTO_WB = True
ISP_BRIGHTNESS = 0           # -3..+3
ISP_CONTRAST = 1             # -3..+3
ISP_SATURATION = 0           # -3..+3
# H7 on-chip lighting/focus pre-filter:
# 0=Off (fastest), 1=Adaptive HistEq (CLAHE), 2=Global HistEq, 3=Laplacian Sharpen, 4=Denoise+CLAHE
H7_FILTER = 0

# ---- Binary protocol FROI v2 (38-byte little-endian header) ----
# Fields (19):
#   magic(4s), version(B), pkt_type(B), frame_id(H), face_idx(B), face_count(B),
#   img_w(H), img_h(H), rx(H), ry(H), rw(H), rh(H), fps_x10(H), h7_ms(H),
#   jpg_len(I), exp_us(I), gain_db_x10(H), luma_mean(B), h7_filter(B)
MAGIC = b"FROI"
PROTO_VERSION = 2
PKT_HEARTBEAT = 0
PKT_FACE_ROI = 1
PKT_FULL_PREVIEW = 2
HEADER_FMT = "<4sBBHBBHHHHHHHHIIHBB"

# Live mutable state
_state = {
    "orient": ORIENTATION,
    "ae": 1 if AUTO_EXPOSURE else 0,
    "exp_us": int(MANUAL_EXP_US),
    "ag": 1 if AUTO_GAIN else 0,
    "gain_db": float(MANUAL_GAIN_DB),
    "awb": 1 if AUTO_WB else 0,
    "bri": int(ISP_BRIGHTNESS),
    "con": int(ISP_CONTRAST),
    "sat": int(ISP_SATURATION),
    "flt": int(H7_FILTER),
    "haar_th": float(HAAR_THRESHOLD),
    "haar_sc": float(HAAR_SCALE),
    "prv": int(PREVIEW_EVERY_N),
    "hb": int(HEARTBEAT_EVERY_N),
    "q": int(ROI_JPEG_QUALITY),
}


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _apply_orientation(orient):
    if orient == "cw90":
        sensor.set_transpose(True)
        sensor.set_hmirror(True)
        sensor.set_vflip(False)
    elif orient == "ccw90":
        sensor.set_transpose(True)
        sensor.set_hmirror(False)
        sensor.set_vflip(True)
    elif orient == "flip180":
        sensor.set_transpose(False)
        sensor.set_hmirror(True)
        sensor.set_vflip(True)
    else:
        sensor.set_transpose(False)
        sensor.set_hmirror(False)
        sensor.set_vflip(False)


def _apply_isp():
    try:
        sensor.set_brightness(_clamp(_state["bri"], -3, 3))
    except Exception:
        pass
    try:
        sensor.set_contrast(_clamp(_state["con"], -3, 3))
    except Exception:
        pass
    try:
        sensor.set_saturation(_clamp(_state["sat"], -3, 3))
    except Exception:
        pass
    try:
        if _state["ae"]:
            sensor.set_auto_exposure(True)
        else:
            sensor.set_auto_exposure(False, exposure_us=_clamp(_state["exp_us"], 500, 150000))
    except Exception:
        pass
    try:
        if _state["ag"]:
            sensor.set_auto_gain(True)
        else:
            sensor.set_auto_gain(False, gain_db=_clamp(_state["gain_db"], 0.0, 24.0))
    except Exception:
        pass
    try:
        sensor.set_auto_whitebal(bool(_state["awb"]))
    except Exception:
        pass


def _configure_sensor():
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    sensor.set_framesize(sensor.QVGA)
    _apply_orientation(_state["orient"])
    sensor.skip_frames(time=WARMUP_MS)
    _apply_isp()
    # Read actual dimensions after snapshot (fw v4.0.1 quirk with set_transpose)
    im = sensor.snapshot()
    w = im.width()
    h = im.height()
    del im
    return w, h


def _clamp_padded_roi(x, y, w, h, img_w, img_h):
    pad_x = int(w * ROI_PAD_RATIO)
    pad_y = int(h * ROI_PAD_RATIO)
    x0 = x - pad_x
    y0 = y - pad_y
    x1 = x + w + pad_x
    y1 = y + h + pad_y
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > img_w:
        x1 = img_w
    if y1 > img_h:
        y1 = img_h
    rw = x1 - x0
    rh = y1 - y0
    if rw < 16:
        rw = 16 if (x0 + 16) <= img_w else (img_w - x0)
    if rh < 16:
        rh = 16 if (y0 + 16) <= img_h else (img_h - y0)
    return (x0, y0, rw, rh)


def _apply_h7_filter(img, flt):
    if flt == 0:
        return
    try:
        if flt == 1:
            img.histeq(adaptive=True, clip_limit=2.0)
        elif flt == 2:
            img.histeq()
        elif flt == 3:
            img.laplacian(1, sharpen=True)
        elif flt == 4:
            img.mean(1)
            img.histeq(adaptive=True, clip_limit=2.0)
    except Exception:
        pass


def _process_cmd_line(line):
    # Format: SET:KEY=VAL
    if not line.startswith("SET:"):
        return False
    body = line[4:]
    eq = body.find("=")
    if eq <= 0:
        return False
    key = body[:eq].strip()
    val = body[eq + 1 :].strip()
    orient_changed = False

    try:
        if key == "ORIENT" and val in ("cw90", "ccw90", "landscape", "flip180"):
            if val != _state["orient"]:
                _state["orient"] = val
                _apply_orientation(val)
                sensor.skip_frames(time=120)
                orient_changed = True
        elif key == "AE":
            _state["ae"] = 1 if int(val) else 0
            if _state["ae"]:
                sensor.set_auto_exposure(True)
            else:
                sensor.set_auto_exposure(False, exposure_us=_clamp(_state["exp_us"], 500, 150000))
        elif key == "EXP":
            _state["exp_us"] = _clamp(int(val), 500, 150000)
            _state["ae"] = 0
            sensor.set_auto_exposure(False, exposure_us=_state["exp_us"])
        elif key == "AG":
            _state["ag"] = 1 if int(val) else 0
            if _state["ag"]:
                sensor.set_auto_gain(True)
            else:
                sensor.set_auto_gain(False, gain_db=_clamp(_state["gain_db"], 0.0, 24.0))
        elif key == "GAIN":
            _state["gain_db"] = _clamp(float(val), 0.0, 24.0)
            _state["ag"] = 0
            sensor.set_auto_gain(False, gain_db=_state["gain_db"])
        elif key == "AWB":
            _state["awb"] = 1 if int(val) else 0
            sensor.set_auto_whitebal(bool(_state["awb"]))
        elif key == "BRI":
            _state["bri"] = _clamp(int(val), -3, 3)
            sensor.set_brightness(_state["bri"])
        elif key == "CON":
            _state["con"] = _clamp(int(val), -3, 3)
            sensor.set_contrast(_state["con"])
        elif key == "SAT":
            _state["sat"] = _clamp(int(val), -3, 3)
            sensor.set_saturation(_state["sat"])
        elif key == "FLT":
            _state["flt"] = _clamp(int(val), 0, 4)
        elif key == "HAAR":
            _state["haar_th"] = _clamp(int(val) / 100.0, 0.35, 0.98)
        elif key == "PRV":
            _state["prv"] = _clamp(int(val), 0, 60)
        elif key == "Q":
            _state["q"] = _clamp(int(val), 30, 95)
    except Exception:
        pass
    return orient_changed


def _poll_commands(vcp, rx_buf):
    orient_changed = False
    while vcp.any():
        data = vcp.read(64)
        if not data:
            break
        rx_buf += data
        if len(rx_buf) > 512:
            rx_buf = rx_buf[-256:]
    while b"\n" in rx_buf:
        nl = rx_buf.find(b"\n")
        raw_line = rx_buf[:nl]
        rx_buf = rx_buf[nl + 1 :]
        try:
            line = raw_line.decode().strip()
        except Exception:
            continue
        if line and _process_cmd_line(line):
            orient_changed = True
    return rx_buf, orient_changed


def _send_packet(
    vcp,
    pkt_type,
    frame_id,
    face_idx,
    face_count,
    img_w,
    img_h,
    rx,
    ry,
    rw,
    rh,
    fps_x10,
    h7_ms,
    exp_us,
    gain_x10,
    luma_mean,
    h7_flt,
    payload,
):
    jpg_len = len(payload) if payload is not None else 0
    hdr = ustruct.pack(
        HEADER_FMT,
        MAGIC,
        PROTO_VERSION,
        pkt_type,
        frame_id & 0xFFFF,
        face_idx & 0xFF,
        face_count & 0xFF,
        img_w,
        img_h,
        rx,
        ry,
        rw,
        rh,
        fps_x10 & 0xFFFF,
        h7_ms & 0xFFFF,
        jpg_len,
        exp_us & 0xFFFFFFFF,
        gain_x10 & 0xFFFF,
        luma_mean & 0xFF,
        h7_flt & 0xFF,
    )
    vcp.send(hdr)
    if jpg_len > 0:
        vcp.send(payload)


IMG_W, IMG_H = _configure_sensor()
face_cascade = image.HaarCascade("frontalface", stages=HAAR_STAGES)
vcp = pyb.USB_VCP()
clock = time.clock()
frame_id = 0
rx_buf = b""
last_exp_us = 0
last_gain_x10 = 0
last_luma = 0

while True:
    t0 = time.ticks_ms()
    clock.tick()

    if vcp.any():
        rx_buf, orient_changed = _poll_commands(vcp, rx_buf)
        if orient_changed:
            _tmp = sensor.snapshot()
            IMG_W = _tmp.width()
            IMG_H = _tmp.height()
            del _tmp

    img = sensor.snapshot()

    # Sample live sensor exposure/gain/luma every 10 frames (negligible overhead)
    if (frame_id % 10) == 0:
        try:
            last_exp_us = int(sensor.get_exposure_us())
            last_gain_x10 = int(sensor.get_gain_db() * 10.0)
        except Exception:
            pass
        try:
            st = img.get_statistics(roi=(0, 0, IMG_W, IMG_H))
            # LAB L-channel mean is 0..100 -> scale to 0..255
            last_luma = _clamp(int(st.l_mean() * 2.55), 0, 255)
        except Exception:
            pass

    if _state["flt"] != 0:
        _apply_h7_filter(img, _state["flt"])

    faces = img.find_features(
        face_cascade,
        threshold=_state["haar_th"],
        scale_factor=_state["haar_sc"],
    )

    fps = clock.fps()
    fps_x10 = int(fps * 10.0)
    if fps_x10 > 65535:
        fps_x10 = 65535
    h7_ms = time.ticks_diff(time.ticks_ms(), t0)
    if h7_ms < 0:
        h7_ms = 0

    if faces:
        if len(faces) > 1:
            faces.sort(key=lambda r: r[2] * r[3], reverse=True)
        n_send = len(faces) if len(faces) <= MAX_FACES else MAX_FACES

        for idx in range(n_send):
            fx, fy, fw, fh = faces[idx]
            rx, ry, rw, rh = _clamp_padded_roi(fx, fy, fw, fh, IMG_W, IMG_H)
            crop = img.copy(roi=(rx, ry, rw, rh))
            jpg = crop.compress(quality=_state["q"])
            _send_packet(
                vcp,
                PKT_FACE_ROI,
                frame_id,
                idx,
                n_send,
                IMG_W,
                IMG_H,
                rx,
                ry,
                rw,
                rh,
                fps_x10,
                h7_ms,
                last_exp_us,
                last_gain_x10,
                last_luma,
                _state["flt"],
                jpg.bytearray(),
            )
            del jpg
            del crop
    else:
        hb = _state["hb"]
        if hb > 0 and (frame_id % hb == 0):
            _send_packet(
                vcp,
                PKT_HEARTBEAT,
                frame_id,
                0,
                0,
                IMG_W,
                IMG_H,
                0,
                0,
                0,
                0,
                fps_x10,
                h7_ms,
                last_exp_us,
                last_gain_x10,
                last_luma,
                _state["flt"],
                None,
            )

    prv = _state["prv"]
    if prv > 0 and (frame_id % prv == 0):
        prev_jpg = img.compress(quality=PREVIEW_JPEG_QUALITY)
        _send_packet(
            vcp,
            PKT_FULL_PREVIEW,
            frame_id,
            0,
            len(faces),
            IMG_W,
            IMG_H,
            0,
            0,
            IMG_W,
            IMG_H,
            fps_x10,
            h7_ms,
            last_exp_us,
            last_gain_x10,
            last_luma,
            _state["flt"],
            prev_jpg.bytearray(),
        )
        del prev_jpg

    frame_id = (frame_id + 1) & 0xFFFF
    if (frame_id & 0x3F) == 0:
        gc.collect()
