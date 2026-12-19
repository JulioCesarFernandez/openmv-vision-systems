"""Hybrid-Edge-Forge — Architecture A (Smart ROI Offloading) + Live Optical/Lighting HUD.

Features:
- Upright vertical orientation by default (`cw90`, live-rotatable with key `r`).
- Live bidirectional USB VCP controls (Trackbars + presets) for OV5640 exposure,
  gain, AWB, brightness, contrast, saturation, H7 pre-filters, and host filters
  (LAB CLAHE, Gamma LUT, Unsharp Mask sharpening, bilateral denoise).
- Real-time optical Focus Assistant (Laplacian variance + Peak Hold bar) to aid
  manual M12 lens focusing.
- Persistent ISP profile (`config/camera_isp_profile.json`, press `s` to save).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from host.face_engine import FaceResult, FaceSemanticEngine
from host.image_filters import (
    DEFAULT_ISP_PROFILE,
    LIGHTING_PRESETS,
    ORIENTATIONS,
    CameraISPProfile,
    HostImageEnhancer,
    classify_exposure,
    compute_focus_score,
)
from host.protocol import H7_FILTER_NAMES, ROIPacket
from host.usb_roi_receiver import LinkStats, MockRoiReceiver, USBRoiReceiver

HUD_WIN = "Hybrid-Edge-Forge — Architecture A (Smart ROI)"
CTRL_WIN = "Live Camera & Lighting Controls"


def _noop(_val: int) -> None:
    pass


class LiveControlPanel:
    """OpenCV/Qt Trackbar panel syncing live ISP + filter settings to H7 & Host."""

    def __init__(self, profile: CameraISPProfile) -> None:
        self.profile = profile
        self._last_sent: dict[str, int] = {}
        self._last_tx_ts: float = 0.0
        self._created = False

    def create(self) -> None:
        cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CTRL_WIN, 440, 560)
        p = self.profile
        cv2.createTrackbar("AutoExp (0/1)", CTRL_WIN, p.auto_exposure, 1, _noop)
        cv2.createTrackbar("Exp ms (1-100)", CTRL_WIN, p.exp_ms, 100, _noop)
        cv2.createTrackbar("AutoGain (0/1)", CTRL_WIN, p.auto_gain, 1, _noop)
        cv2.createTrackbar("Gain dB (0-24)", CTRL_WIN, p.gain_db, 24, _noop)
        cv2.createTrackbar("AutoWB (0/1)", CTRL_WIN, p.auto_wb, 1, _noop)
        cv2.createTrackbar("Bright (-3..+3)", CTRL_WIN, p.brightness + 3, 6, _noop)
        cv2.createTrackbar("Contr (-3..+3)", CTRL_WIN, p.contrast + 3, 6, _noop)
        cv2.createTrackbar("Satur (-3..+3)", CTRL_WIN, p.saturation + 3, 6, _noop)
        cv2.createTrackbar("H7 Flt (0-4)", CTRL_WIN, p.h7_filter, 4, _noop)
        cv2.createTrackbar("CLAHE (0-45)", CTRL_WIN, p.host_clahe_x10, 45, _noop)
        cv2.createTrackbar("Gamma (50-200)", CTRL_WIN, p.host_gamma_x100, 200, _noop)
        cv2.createTrackbar("Sharp % (0-200)", CTRL_WIN, p.host_sharp_pct, 200, _noop)
        cv2.createTrackbar("Denoise (0/1)", CTRL_WIN, p.host_denoise, 1, _noop)
        cv2.createTrackbar("Haar Th (35-95)", CTRL_WIN, p.haar_thresh_pct, 95, _noop)
        cv2.createTrackbar("Preview N (0-30)", CTRL_WIN, p.preview_every, 30, _noop)
        self._created = True
        self._snapshot_last_sent()

    def _snapshot_last_sent(self) -> None:
        p = self.profile
        self._last_sent = {
            "AE": p.auto_exposure,
            "EXP": p.exp_ms,
            "AG": p.auto_gain,
            "GAIN": p.gain_db,
            "AWB": p.auto_wb,
            "BRI": p.brightness,
            "CON": p.contrast,
            "SAT": p.saturation,
            "FLT": p.h7_filter,
            "HAAR": p.haar_thresh_pct,
            "PRV": p.preview_every,
        }

    def sync_trackbars_from_profile(self) -> None:
        if not self._created:
            return
        p = self.profile
        cv2.setTrackbarPos("AutoExp (0/1)", CTRL_WIN, p.auto_exposure)
        cv2.setTrackbarPos("Exp ms (1-100)", CTRL_WIN, max(1, p.exp_ms))
        cv2.setTrackbarPos("AutoGain (0/1)", CTRL_WIN, p.auto_gain)
        cv2.setTrackbarPos("Gain dB (0-24)", CTRL_WIN, p.gain_db)
        cv2.setTrackbarPos("AutoWB (0/1)", CTRL_WIN, p.auto_wb)
        cv2.setTrackbarPos("Bright (-3..+3)", CTRL_WIN, p.brightness + 3)
        cv2.setTrackbarPos("Contr (-3..+3)", CTRL_WIN, p.contrast + 3)
        cv2.setTrackbarPos("Satur (-3..+3)", CTRL_WIN, p.saturation + 3)
        cv2.setTrackbarPos("H7 Flt (0-4)", CTRL_WIN, p.h7_filter)
        cv2.setTrackbarPos("CLAHE (0-45)", CTRL_WIN, p.host_clahe_x10)
        cv2.setTrackbarPos("Gamma (50-200)", CTRL_WIN, max(50, p.host_gamma_x100))
        cv2.setTrackbarPos("Sharp % (0-200)", CTRL_WIN, p.host_sharp_pct)
        cv2.setTrackbarPos("Denoise (0/1)", CTRL_WIN, p.host_denoise)
        cv2.setTrackbarPos("Haar Th (35-95)", CTRL_WIN, max(35, p.haar_thresh_pct))
        cv2.setTrackbarPos("Preview N (0-30)", CTRL_WIN, p.preview_every)

    def poll_and_send(self, receiver: USBRoiReceiver | MockRoiReceiver, now: float) -> None:
        if not self._created:
            return
        p = self.profile
        # Read host-side filters every frame (instant zero-USB feedback)
        p.host_clahe_x10 = cv2.getTrackbarPos("CLAHE (0-45)", CTRL_WIN)
        p.host_gamma_x100 = max(50, cv2.getTrackbarPos("Gamma (50-200)", CTRL_WIN))
        p.host_sharp_pct = cv2.getTrackbarPos("Sharp % (0-200)", CTRL_WIN)
        p.host_denoise = cv2.getTrackbarPos("Denoise (0/1)", CTRL_WIN)

        # Debounce H7 USB commands to 80 ms so smooth dragging never floods VCP
        if now - self._last_tx_ts < 0.08:
            return

        ae = cv2.getTrackbarPos("AutoExp (0/1)", CTRL_WIN)
        exp_ms = max(1, cv2.getTrackbarPos("Exp ms (1-100)", CTRL_WIN))
        ag = cv2.getTrackbarPos("AutoGain (0/1)", CTRL_WIN)
        gain_db = cv2.getTrackbarPos("Gain dB (0-24)", CTRL_WIN)
        awb = cv2.getTrackbarPos("AutoWB (0/1)", CTRL_WIN)
        bri = cv2.getTrackbarPos("Bright (-3..+3)", CTRL_WIN) - 3
        con = cv2.getTrackbarPos("Contr (-3..+3)", CTRL_WIN) - 3
        sat = cv2.getTrackbarPos("Satur (-3..+3)", CTRL_WIN) - 3
        flt = cv2.getTrackbarPos("H7 Flt (0-4)", CTRL_WIN)
        haar = max(35, cv2.getTrackbarPos("Haar Th (35-95)", CTRL_WIN))
        prv = cv2.getTrackbarPos("Preview N (0-30)", CTRL_WIN)

        cmds: list[tuple[str, object]] = []

        # If user moved manual Exp slider while AutoExp was on, auto-switch AE->0
        if exp_ms != self._last_sent["EXP"] and ae == self._last_sent["AE"] and ae == 1:
            ae = 0
            cv2.setTrackbarPos("AutoExp (0/1)", CTRL_WIN, 0)
        if gain_db != self._last_sent["GAIN"] and ag == self._last_sent["AG"] and ag == 1:
            ag = 0
            cv2.setTrackbarPos("AutoGain (0/1)", CTRL_WIN, 0)

        if ae != self._last_sent["AE"]:
            cmds.append(("AE", ae))
            if ae == 0:
                cmds.append(("EXP", exp_ms * 1000))
        elif ae == 0 and exp_ms != self._last_sent["EXP"]:
            cmds.append(("EXP", exp_ms * 1000))

        if ag != self._last_sent["AG"]:
            cmds.append(("AG", ag))
            if ag == 0:
                cmds.append(("GAIN", gain_db))
        elif ag == 0 and gain_db != self._last_sent["GAIN"]:
            cmds.append(("GAIN", gain_db))

        for key, val in (
            ("AWB", awb),
            ("BRI", bri),
            ("CON", con),
            ("SAT", sat),
            ("FLT", flt),
            ("HAAR", haar),
            ("PRV", prv),
        ):
            if val != self._last_sent[key]:
                cmds.append((key, val))

        p.auto_exposure = ae
        p.exp_ms = exp_ms
        p.auto_gain = ag
        p.gain_db = gain_db
        p.auto_wb = awb
        p.brightness = bri
        p.contrast = con
        p.saturation = sat
        p.h7_filter = flt
        p.haar_thresh_pct = haar
        p.preview_every = prv

        if cmds:
            receiver.send_commands(cmds)
            self._snapshot_last_sent()
            self._last_tx_ts = now

        # Draw compact cheat-sheet card inside the control window
        card = np.full((118, 440, 3), (24, 26, 30), dtype=np.uint8)
        lines = [
            f"Orient: {p.orientation} | H7 Flt: {H7_FILTER_NAMES.get(p.h7_filter, p.h7_filter)}",
            f"Host: CLAHE={p.host_clahe_x10/10:.1f} Gamma={p.host_gamma_x100/100:.2f} Sharp={p.host_sharp_pct}% Den={p.host_denoise}",
            "Presets: [1] Auto  [2] LowLight  [3] Backlit  [4] Bright",
            "Keys: [r] Rotate  [s] Save profile  [e] Enroll  [f] FocusPeak",
            "H7 Flt: 0=Off  1=CLAHE  2=HistEq  3=Sharp  4=Den+CLAHE",
        ]
        for i, txt in enumerate(lines):
            col = (180, 235, 255) if i < 2 else (210, 210, 215)
            cv2.putText(card, txt, (8, 20 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.imshow(CTRL_WIN, card)


def _render_hud(
    canvas: np.ndarray,
    last_roi_pkt: Optional[ROIPacket],
    last_roi_img: Optional[np.ndarray],
    last_res: Optional[FaceResult],
    stats: LinkStats,
    profile: CameraISPProfile,
    roi_age_s: float,
    focus_score: float,
    focus_peak: float,
    gallery_count: int,
    status_msg: str = "",
) -> np.ndarray:
    h, w = canvas.shape[:2]
    scale = 2 if max(h, w) <= 320 else 1
    vis = cv2.resize(canvas, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)

    # Paste latest enhanced ROI crop if fresh (< 1.0 s)
    if last_roi_pkt is not None and last_roi_img is not None and roi_age_s < 1.0:
        rx, ry, rw, rh = last_roi_pkt.roi
        x0, y0 = rx * scale, ry * scale
        x1, y1 = min(vis.shape[1], (rx + rw) * scale), min(vis.shape[0], (ry + rh) * scale)
        if x1 > x0 and y1 > y0:
            crop_scaled = cv2.resize(last_roi_img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            vis[y0:y1, x0:x1] = crop_scaled

        # Cyan box = H7 Haar ROI proposal
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 220, 0), 2)

        if last_res is not None and last_res.verified and last_res.bbox_roi is not None:
            bx, by, bw, bh = last_res.bbox_roi
            fx0 = (rx + bx) * scale
            fy0 = (ry + by) * scale
            fx1 = (rx + bx + bw) * scale
            fy1 = (ry + by + bh) * scale
            color = (0, 230, 80) if last_res.identity != "Unknown" else (255, 80, 220)
            cv2.rectangle(vis, (fx0, fy0), (fx1, fy1), color, 2)
            if last_res.landmarks_roi:
                for lx, ly in last_res.landmarks_roi:
                    cv2.circle(
                        vis,
                        (int(round((rx + lx) * scale)), int(round((ry + ly) * scale))),
                        2,
                        (0, 255, 255),
                        -1,
                    )
            label = f"{last_res.identity} ({last_res.similarity:.2f}) | YN:{last_res.score:.2f}"
            cv2.putText(
                vis,
                label,
                (max(4, fx0), max(18, fy0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )
        elif last_res is not None:
            cv2.putText(
                vis,
                "Haar FP rejected by YuNet",
                (max(4, x0), max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 120, 255),
                1,
                cv2.LINE_AA,
            )

    # Top telemetry bar (116 px)
    bar_h = 116
    panel_w = max(vis.shape[1], 480)
    if vis.shape[1] < panel_w:
        pad = np.full((vis.shape[0], panel_w - vis.shape[1], 3), (18, 20, 24), dtype=np.uint8)
        vis = np.hstack([vis, pad])

    panel = np.full((bar_h, panel_w, 3), (20, 22, 26), dtype=np.uint8)
    state_str = "ACTIVE ROI" if (last_roi_pkt and roi_age_s < 0.6) else "IDLE (0 KB/s img)"
    state_col = (80, 255, 120) if "ACTIVE" in state_str else (160, 185, 210)
    exp_tag, exp_col = classify_exposure(stats.last_luma_mean)
    flt_name = H7_FILTER_NAMES.get(stats.last_h7_filter, str(stats.last_h7_filter))

    cv2.putText(
        panel,
        f"ARCH A: SMART ROI  [{state_str}]  Orient:{profile.orientation}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        state_col,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"H7: {stats.last_h7_fps:4.1f} FPS ({stats.last_h7_ms}ms) | USB: {stats.kbps:5.1f} KB/s | ROI: {stats.last_roi_bytes}B",
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"ISP: Exp {stats.last_exp_us/1000.0:4.1f}ms | Gain {stats.last_gain_db:4.1f}dB | Luma {stats.last_luma_mean:3d} [{exp_tag}] | Flt:{flt_name}",
        (10, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        exp_col,
        1,
        cv2.LINE_AA,
    )
    host_str = (
        f"Host: dec {last_res.decode_ms:.1f}+YN {last_res.yunet_ms:.1f}+SF {last_res.sface_ms:.1f}ms"
        if last_res is not None
        else "Host: waiting for face ROI..."
    )
    cv2.putText(
        panel,
        f"{host_str} | Gal:{gallery_count} | [1-4]Preset [r]Rot [s]Save [e]Enroll",
        (10, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )

    # Real-time Focus Sharpness Meter bar (bottom of telemetry header)
    bar_x, bar_y, bar_w, bar_hh = 10, 96, panel_w - 190, 12
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_hh), (55, 58, 65), -1)
    norm_max = max(300.0, focus_peak * 1.15)
    fill_w = int(min(1.0, focus_score / norm_max) * bar_w)
    peak_x = bar_x + int(min(1.0, focus_peak / norm_max) * bar_w)
    f_col = (60, 235, 110) if (focus_peak > 10 and focus_score >= 0.85 * focus_peak) else (0, 200, 255)
    if fill_w > 0:
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_hh), f_col, -1)
    if focus_peak > 1:
        cv2.line(panel, (peak_x, bar_y - 2), (peak_x, bar_y + bar_hh + 2), (0, 255, 255), 2)
    cv2.putText(
        panel,
        f"FOCUS {focus_score:5.0f} (pk {focus_peak:4.0f})",
        (bar_x + bar_w + 8, bar_y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (220, 240, 255),
        1,
        cv2.LINE_AA,
    )

    if status_msg:
        cv2.putText(
            vis,
            status_msg,
            (10, vis.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return np.vstack([panel, vis])


def _load_effective_profile(args: argparse.Namespace) -> CameraISPProfile:
    profile = CameraISPProfile.load(Path(args.profile)) if not args.no_saved_profile else CameraISPProfile()
    if args.preset:
        for k, v in LIGHTING_PRESETS[args.preset].items():
            setattr(profile, k, v)
    if args.orientation is not None:
        profile.orientation = args.orientation
    if args.haar_threshold is not None:
        profile.haar_thresh_pct = int(round(args.haar_threshold * 100))
    if args.jpeg_quality is not None:
        profile.jpeg_quality = args.jpeg_quality
    if args.preview_every is not None:
        profile.preview_every = args.preview_every
    if args.h7_filter is not None:
        profile.h7_filter = args.h7_filter
    return profile


def run_app(args: argparse.Namespace) -> int:
    profile = _load_effective_profile(args)
    engine = FaceSemanticEngine(score_threshold=args.yunet_threshold)
    enhancer = HostImageEnhancer()

    overrides = {
        "ORIENTATION": profile.orientation,
        "HAAR_THRESHOLD": profile.haar_thresh_pct / 100.0,
        "HAAR_SCALE": args.haar_scale,
        "ROI_JPEG_QUALITY": profile.jpeg_quality,
        "PREVIEW_EVERY_N": profile.preview_every,
        "HEARTBEAT_EVERY_N": args.heartbeat_every,
        "AUTO_EXPOSURE": bool(profile.auto_exposure),
        "MANUAL_EXP_US": profile.exp_ms * 1000,
        "AUTO_GAIN": bool(profile.auto_gain),
        "MANUAL_GAIN_DB": float(profile.gain_db),
        "AUTO_WB": bool(profile.auto_wb),
        "ISP_BRIGHTNESS": profile.brightness,
        "ISP_CONTRAST": profile.contrast,
        "ISP_SATURATION": profile.saturation,
        "H7_FILTER": profile.h7_filter,
    }

    if args.mock:
        receiver: USBRoiReceiver | MockRoiReceiver = MockRoiReceiver(
            image_path=Path(args.mock_image) if args.mock_image else None
        )
    else:
        receiver = USBRoiReceiver(port=args.port, firmware_overrides=overrides)

    print(
        f"[SmartROI] Starting Architecture A "
        f"({'MOCK' if args.mock else (args.port or 'auto-USB')}, "
        f"orientation={profile.orientation}, preview_every={profile.preview_every}, "
        f"h7_filter={H7_FILTER_NAMES.get(profile.h7_filter, profile.h7_filter)})..."
    )

    verified_count = 0
    rejected_count = 0
    decode_times: list[float] = []
    yunet_times: list[float] = []
    sface_times: list[float] = []
    roi_sizes: list[int] = []
    h7_fps_samples: list[float] = []

    last_roi_pkt: Optional[ROIPacket] = None
    last_roi_img: Optional[np.ndarray] = None
    last_res: Optional[FaceResult] = None
    last_roi_ts = 0.0
    raw_preview_img: Optional[np.ndarray] = None
    preview_dirty = False
    last_host_flt_key: Optional[tuple[int, int, int, int]] = None
    bg_canvas: Optional[np.ndarray] = None
    focus_score = 0.0
    focus_peak = 0.0
    status_msg = ""
    status_until = 0.0
    enroll_idx = len(engine.gallery) + 1

    panel = LiveControlPanel(profile)
    if not args.headless:
        cv2.namedWindow(HUD_WIN, cv2.WINDOW_AUTOSIZE)
        panel.create()

    with receiver:
        t0 = time.monotonic()
        last_log = t0

        while True:
            now = time.monotonic()
            if receiver.error is not None:
                print(f"[SmartROI] Receiver error: {receiver.error}", file=sys.stderr)
                return 1

            if args.seconds > 0 and (now - t0) >= args.seconds:
                break

            if not args.headless:
                panel.poll_and_send(receiver, now)

            stats = receiver.get_stats()
            if stats.last_h7_fps > 0:
                h7_fps_samples.append(stats.last_h7_fps)

            if bg_canvas is None or bg_canvas.shape[:2] != (stats.last_img_h, stats.last_img_w):
                bg_canvas = np.full((stats.last_img_h, stats.last_img_w, 3), (30, 32, 36), dtype=np.uint8)
                raw_preview_img = None

            prev_pkt = receiver.pop_latest_preview()
            if prev_pkt is not None and prev_pkt.jpeg_bytes:
                prev_img, _ = engine.decode_jpeg(prev_pkt.jpeg_bytes)
                if prev_img is not None:
                    raw_preview_img = prev_img
                    preview_dirty = True
                    # Measure focus on raw optical image before digital sharpening
                    focus_score = compute_focus_score(raw_preview_img)
                    if focus_score > focus_peak:
                        focus_peak = focus_score

            host_flt_key = (
                profile.host_clahe_x10,
                profile.host_gamma_x100,
                profile.host_sharp_pct,
                profile.host_denoise,
            )
            if raw_preview_img is not None and (preview_dirty or host_flt_key != last_host_flt_key):
                bg_canvas = enhancer.enhance(raw_preview_img, profile)
                preview_dirty = False
                last_host_flt_key = host_flt_key

            roi_pkt = receiver.pop_latest_roi()
            if roi_pkt is not None and roi_pkt.jpeg_bytes:
                raw_crop, dec_ms = engine.decode_jpeg(roi_pkt.jpeg_bytes)
                if raw_crop is not None:
                    focus_score = compute_focus_score(raw_crop)
                    if focus_score > focus_peak:
                        focus_peak = focus_score
                    enh_crop = enhancer.enhance(raw_crop, profile)
                    res = engine.process_roi_bgr(enh_crop, decode_ms=dec_ms)
                    last_roi_pkt = roi_pkt
                    last_roi_img = enh_crop
                    last_res = res
                    last_roi_ts = now
                    roi_sizes.append(len(roi_pkt.jpeg_bytes))
                    decode_times.append(res.decode_ms)
                    yunet_times.append(res.yunet_ms)
                    if res.verified:
                        verified_count += 1
                        sface_times.append(res.sface_ms)
                    else:
                        rejected_count += 1

                    if args.save_sample and verified_count == 1:
                        out_p = Path(args.save_sample)
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_p), enh_crop)

            if args.headless:
                if now - last_log >= 1.0:
                    print(
                        f"  t={now - t0:4.1f}s | H7={stats.last_h7_fps:4.1f} FPS ({stats.last_h7_ms}ms) "
                        f"| Exp={stats.last_exp_us/1000.0:4.1f}ms Gain={stats.last_gain_db:4.1f}dB "
                        f"Luma={stats.last_luma_mean:3d} Flt={stats.last_h7_filter} "
                        f"| USB={stats.kbps:5.1f} KB/s | ROI={stats.roi_packets} HB={stats.heartbeat_packets} "
                        f"PRV={stats.preview_packets} | ver={verified_count} rej={rejected_count}"
                    )
                    last_log = now
                time.sleep(0.005)
            else:
                msg = status_msg if now < status_until else ""
                hud = _render_hud(
                    bg_canvas,
                    last_roi_pkt,
                    last_roi_img,
                    last_res,
                    stats,
                    profile,
                    roi_age_s=(now - last_roi_ts) if last_roi_ts else 999.0,
                    focus_score=focus_score,
                    focus_peak=focus_peak,
                    gallery_count=len(engine.gallery),
                    status_msg=msg,
                )
                cv2.imshow(HUD_WIN, hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    preset_name = ("auto", "low_light", "backlit", "bright")[key - ord("1")]
                    for k, v in LIGHTING_PRESETS[preset_name].items():
                        setattr(profile, k, v)
                    panel.sync_trackbars_from_profile()
                    receiver.send_commands(profile.to_h7_commands())
                    panel._snapshot_last_sent()
                    status_msg = f"Preset applied: {preset_name}"
                    status_until = now + 2.2
                    print(f"[SmartROI] {status_msg}")
                elif key == ord("r"):
                    idx = ORIENTATIONS.index(profile.orientation) if profile.orientation in ORIENTATIONS else 0
                    profile.orientation = ORIENTATIONS[(idx + 1) % len(ORIENTATIONS)]
                    receiver.send_command("ORIENT", profile.orientation)
                    focus_peak = 0.0
                    status_msg = f"Orientation -> {profile.orientation}"
                    status_until = now + 2.2
                    print(f"[SmartROI] {status_msg}")
                elif key == ord("s"):
                    profile.save(Path(args.profile))
                    status_msg = f"Saved ISP profile -> {Path(args.profile).name}"
                    status_until = now + 2.5
                    print(f"[SmartROI] {status_msg}")
                elif key == ord("f"):
                    focus_peak = focus_score
                    status_msg = "Focus peak reset"
                    status_until = now + 1.5
                elif key == ord("e"):
                    if last_res is not None and last_res.verified and last_res.embedding is not None:
                        name = args.enroll_name or f"Usuario_{enroll_idx}"
                        n_vecs = engine.enroll(name, last_res.embedding)
                        enroll_idx += 1
                        status_msg = f"Enrolled '{name}' ({n_vecs} sample(s))"
                        status_until = now + 2.5
                        print(f"[SmartROI] {status_msg}")
                    else:
                        status_msg = "No verified face to enroll"
                        status_until = now + 2.0

        final_stats = receiver.get_stats()
        elapsed = max(0.001, time.monotonic() - t0)

    if not args.headless:
        cv2.destroyAllWindows()

    avg_h7_fps = float(np.mean(h7_fps_samples)) if h7_fps_samples else 0.0
    avg_kbps = (final_stats.bytes_total / 1024.0) / elapsed
    print("\n=== Architecture A (Smart ROI Offloading) Summary ===")
    print(f"Duration          : {elapsed:.2f} s")
    print(
        f"H7 avg FPS        : {avg_h7_fps:.2f} FPS (last {final_stats.last_h7_fps:.1f} FPS, "
        f"{final_stats.last_h7_ms} ms/frame)"
    )
    print(
        f"ISP last state    : Exp={final_stats.last_exp_us/1000.0:.1f} ms | "
        f"Gain={final_stats.last_gain_db:.1f} dB | Luma={final_stats.last_luma_mean} | "
        f"H7_Flt={H7_FILTER_NAMES.get(final_stats.last_h7_filter, final_stats.last_h7_filter)}"
    )
    print(f"USB avg bandwidth : {avg_kbps:.2f} KB/s ({final_stats.bytes_total} bytes total)")
    print(
        f"Packets           : ROI={final_stats.roi_packets}, Heartbeat={final_stats.heartbeat_packets}, "
        f"Preview={final_stats.preview_packets}, DroppedROI={final_stats.dropped_roi_packets}, "
        f"SyncErr={final_stats.sync_errors}, LiveCmds={final_stats.commands_sent}"
    )
    if roi_sizes:
        print(
            f"ROI JPEG size     : avg {np.mean(roi_sizes):.0f} B "
            f"(min {np.min(roi_sizes)} B, max {np.max(roi_sizes)} B)"
        )
        print(
            f"Host latency      : decode {np.mean(decode_times):.2f} ms | "
            f"YuNet {np.mean(yunet_times):.2f} ms | "
            f"SFace {np.mean(sface_times):.2f} ms"
            if sface_times
            else f"Host latency      : decode {np.mean(decode_times):.2f} ms | "
            f"YuNet {np.mean(yunet_times):.2f} ms (no verified faces)"
        )
    print(f"YuNet filter      : verified={verified_count}, rejected_haar_fp={rejected_count}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hybrid-Edge-Forge Architecture A: Smart ROI + Live ISP Controls")
    p.add_argument("--port", default=None, help="OpenMV serial port (default: auto-detect)")
    p.add_argument(
        "--orientation",
        default=None,
        choices=list(ORIENTATIONS),
        help="Physical camera orientation (default: cw90 = upright vertical)",
    )
    p.add_argument(
        "--preset",
        default=None,
        choices=list(LIGHTING_PRESETS.keys()),
        help="Initial lighting preset (auto, low_light, backlit, bright)",
    )
    p.add_argument("--profile", default=str(DEFAULT_ISP_PROFILE), help="ISP profile JSON path")
    p.add_argument("--no-saved-profile", action="store_true", help="Ignore saved ISP profile on startup")
    p.add_argument("--haar-threshold", type=float, default=None, help="HaarCascade threshold on H7")
    p.add_argument("--haar-scale", type=float, default=1.25, help="HaarCascade scale factor on H7")
    p.add_argument("--jpeg-quality", type=int, default=None, help="ROI JPEG quality (30-95)")
    p.add_argument("--heartbeat-every", type=int, default=15, help="Idle heartbeat interval in frames")
    p.add_argument("--preview-every", type=int, default=None, help="Overview preview every N frames (0=off)")
    p.add_argument("--h7-filter", type=int, default=None, choices=[0, 1, 2, 3, 4], help="H7 pre-filter mode")
    p.add_argument("--yunet-threshold", type=float, default=0.60, help="Host YuNet verification threshold")
    p.add_argument("--enroll-name", default=None, help="Name when pressing 'e' to enroll a face")
    p.add_argument("--headless", action="store_true", help="Run without OpenCV GUI windows")
    p.add_argument("--seconds", type=float, default=0.0, help="Auto-stop after N seconds (0 = infinite)")
    p.add_argument("--save-sample", default=None, help="Save first verified ROI crop to path")
    p.add_argument("--mock", action="store_true", help="Run offline with synthetic ROI packets")
    p.add_argument("--mock-image", default=None, help="Image path for --mock mode")
    return p


if __name__ == "__main__":
    raise SystemExit(run_app(build_parser().parse_args()))
