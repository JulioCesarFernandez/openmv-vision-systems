"""Threaded binary USB VCP receiver + live Host->H7 command channel (FROI v2).

Implements the anti-lag buffer policy required by docs/objectives.md:
a dedicated reader thread continuously drains the OS serial buffer so stale
packets never queue up behind slow consumers, keeping only the latest packet
per packet type, while full-duplex `send_command()` lets the host tune OV5640
exposure/gain/ISP/filters/orientation live without restarting the firmware.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from evaluation.openmv_serial import OpenMVError, OpenMVLink, patch_constants
from host.protocol import (
    HEADER_SIZE,
    MAGIC,
    PKT_FACE_ROI,
    PKT_FULL_PREVIEW,
    PKT_HEARTBEAT,
    ROIPacket,
    unpack_header,
)

DEFAULT_FIRMWARE = Path(__file__).resolve().parent.parent / "openmv_firmware" / "smart_roi_face.py"


@dataclass
class LinkStats:
    bytes_total: int = 0
    roi_packets: int = 0
    heartbeat_packets: int = 0
    preview_packets: int = 0
    dropped_roi_packets: int = 0
    sync_errors: int = 0
    commands_sent: int = 0
    last_h7_fps: float = 0.0
    last_h7_ms: int = 0
    last_img_w: int = 240
    last_img_h: int = 320
    last_face_count: int = 0
    last_roi_bytes: int = 0
    last_exp_us: int = 0
    last_gain_db: float = 0.0
    last_luma_mean: int = 0
    last_h7_filter: int = 0
    started_at: float = field(default_factory=time.monotonic)
    _win_bytes: int = 0
    _win_ts: float = field(default_factory=time.monotonic)
    kbps: float = 0.0

    def record_bytes(self, n: int, now: float) -> None:
        self.bytes_total += n
        self._win_bytes += n
        dt = now - self._win_ts
        if dt >= 0.5:
            self.kbps = (self._win_bytes / 1024.0) / dt
            self._win_bytes = 0
            self._win_ts = now


class USBRoiReceiver:
    """Uploads `smart_roi_face.py` via raw REPL, streams FROI v2, and sends live commands."""

    def __init__(
        self,
        port: Optional[str] = None,
        firmware_path: Path = DEFAULT_FIRMWARE,
        firmware_overrides: Optional[dict] = None,
    ):
        self.port = port
        self.firmware_path = Path(firmware_path)
        self.firmware_overrides = firmware_overrides or {}
        self.link: Optional[OpenMVLink] = None
        self.stats = LinkStats()

        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[Exception] = None

        # Latest-frame slots (anti-lag policy)
        self._latest_roi: Optional[ROIPacket] = None
        self._latest_roi_seq: int = 0
        self._consumed_roi_seq: int = 0

        self._latest_preview: Optional[ROIPacket] = None
        self._latest_preview_seq: int = 0
        self._consumed_preview_seq: int = 0

        self._latest_heartbeat: Optional[ROIPacket] = None

    def start(self) -> None:
        code = self.firmware_path.read_text(encoding="utf-8")
        if self.firmware_overrides:
            code = patch_constants(code, **self.firmware_overrides)

        self.link = OpenMVLink(port=self.port, read_timeout=0.05)
        self.link.open()
        self.link.start_script(code)
        self.stats = LinkStats()
        self._stop_evt.clear()
        self._error = None
        self._thread = threading.Thread(target=self._reader_loop, name="froi-usb-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.link is not None:
            try:
                self.link.close()
            finally:
                self.link = None

    def __enter__(self) -> "USBRoiReceiver":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def error(self) -> Optional[Exception]:
        return self._error

    def send_command(self, key: str, value: object) -> bool:
        """Send a live `SET:KEY=VAL\\n` command to the running OpenMV firmware."""
        if self.link is None or self.link.ser is None or self._stop_evt.is_set():
            return False
        payload = f"SET:{key}={value}\n".encode("ascii", errors="ignore")
        with self._tx_lock:
            try:
                self.link.ser.write(payload)
                with self._lock:
                    self.stats.commands_sent += 1
                return True
            except Exception:
                return False

    def send_commands(self, items: list[tuple[str, object]]) -> int:
        sent = 0
        if not items or self.link is None or self.link.ser is None or self._stop_evt.is_set():
            return 0
        blob = "".join(f"SET:{k}={v}\n" for k, v in items).encode("ascii", errors="ignore")
        with self._tx_lock:
            try:
                self.link.ser.write(blob)
                sent = len(items)
                with self._lock:
                    self.stats.commands_sent += sent
            except Exception:
                return 0
        return sent

    def pop_latest_roi(self) -> Optional[ROIPacket]:
        """Return newest unread FACE_ROI packet (dropping any older queued ones)."""
        with self._lock:
            if self._latest_roi is None or self._latest_roi_seq == self._consumed_roi_seq:
                return None
            self._consumed_roi_seq = self._latest_roi_seq
            return self._latest_roi

    def pop_latest_preview(self) -> Optional[ROIPacket]:
        with self._lock:
            if self._latest_preview is None or self._latest_preview_seq == self._consumed_preview_seq:
                return None
            self._consumed_preview_seq = self._latest_preview_seq
            return self._latest_preview

    def get_stats(self) -> LinkStats:
        with self._lock:
            now = time.monotonic()
            if now - self.stats._win_ts > 1.2 and self.stats._win_bytes == 0:
                self.stats.kbps = 0.0
            return LinkStats(
                bytes_total=self.stats.bytes_total,
                roi_packets=self.stats.roi_packets,
                heartbeat_packets=self.stats.heartbeat_packets,
                preview_packets=self.stats.preview_packets,
                dropped_roi_packets=self.stats.dropped_roi_packets,
                sync_errors=self.stats.sync_errors,
                commands_sent=self.stats.commands_sent,
                last_h7_fps=self.stats.last_h7_fps,
                last_h7_ms=self.stats.last_h7_ms,
                last_img_w=self.stats.last_img_w,
                last_img_h=self.stats.last_img_h,
                last_face_count=self.stats.last_face_count,
                last_roi_bytes=self.stats.last_roi_bytes,
                last_exp_us=self.stats.last_exp_us,
                last_gain_db=self.stats.last_gain_db,
                last_luma_mean=self.stats.last_luma_mean,
                last_h7_filter=self.stats.last_h7_filter,
                started_at=self.stats.started_at,
                kbps=self.stats.kbps,
            )

    def _reader_loop(self) -> None:
        assert self.link is not None and self.link.ser is not None
        ser = self.link.ser
        buf = bytearray()

        try:
            while not self._stop_evt.is_set():
                waiting = ser.in_waiting
                chunk = ser.read(max(1, min(waiting, 16384))) if waiting else ser.read(64)
                if not chunk:
                    continue

                now = time.monotonic()
                buf.extend(chunk)
                with self._lock:
                    self.stats.record_bytes(len(chunk), now)

                if b"\x04Traceback" in buf:
                    idx = buf.find(b"\x04")
                    err_msg = bytes(buf[idx + 1 :]).split(b"\x04")[0].decode(errors="replace").strip()
                    raise OpenMVError(f"OpenMV script crashed: {err_msg}")

                while len(buf) >= HEADER_SIZE:
                    pos = buf.find(MAGIC)
                    if pos == -1:
                        del buf[:-3]
                        break
                    if pos > 0:
                        del buf[:pos]
                        with self._lock:
                            self.stats.sync_errors += 1
                    if len(buf) < HEADER_SIZE:
                        break

                    hdr = unpack_header(bytes(buf[:HEADER_SIZE]))
                    if hdr is None:
                        del buf[:1]
                        with self._lock:
                            self.stats.sync_errors += 1
                        continue

                    (
                        _magic,
                        version,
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
                        jpg_len,
                        exp_us,
                        gain_x10,
                        luma_mean,
                        h7_filter,
                    ) = hdr

                    total_len = HEADER_SIZE + jpg_len
                    if len(buf) < total_len:
                        break

                    jpeg_bytes = bytes(buf[HEADER_SIZE:total_len]) if jpg_len > 0 else b""
                    del buf[:total_len]

                    pkt = ROIPacket(
                        version=version,
                        pkt_type=pkt_type,
                        frame_id=frame_id,
                        face_idx=face_idx,
                        face_count=face_count,
                        img_w=img_w,
                        img_h=img_h,
                        roi_x=rx,
                        roi_y=ry,
                        roi_w=rw,
                        roi_h=rh,
                        h7_fps=fps_x10 / 10.0,
                        h7_ms=h7_ms,
                        exp_us=exp_us,
                        gain_db=gain_x10 / 10.0,
                        luma_mean=luma_mean,
                        h7_filter=h7_filter,
                        jpeg_bytes=jpeg_bytes,
                        recv_ts=now,
                    )
                    self._dispatch(pkt)
        except Exception as exc:
            self._error = exc

    def _dispatch(self, pkt: ROIPacket) -> None:
        with self._lock:
            self.stats.last_h7_fps = pkt.h7_fps
            self.stats.last_h7_ms = pkt.h7_ms
            self.stats.last_img_w = pkt.img_w
            self.stats.last_img_h = pkt.img_h
            self.stats.last_face_count = pkt.face_count
            self.stats.last_exp_us = pkt.exp_us
            self.stats.last_gain_db = pkt.gain_db
            self.stats.last_luma_mean = pkt.luma_mean
            self.stats.last_h7_filter = pkt.h7_filter

            if pkt.pkt_type == PKT_FACE_ROI:
                if self._latest_roi_seq > self._consumed_roi_seq:
                    self.stats.dropped_roi_packets += 1
                self._latest_roi = pkt
                self._latest_roi_seq += 1
                self.stats.roi_packets += 1
                self.stats.last_roi_bytes = len(pkt.jpeg_bytes)
            elif pkt.pkt_type == PKT_HEARTBEAT:
                self._latest_heartbeat = pkt
                self.stats.heartbeat_packets += 1
                self.stats.last_roi_bytes = 0
            elif pkt.pkt_type == PKT_FULL_PREVIEW:
                self._latest_preview = pkt
                self._latest_preview_seq += 1
                self.stats.preview_packets += 1


class MockRoiReceiver:
    """Offline simulator emitting synthetic FROI v2 packets."""

    def __init__(self, image_path: Optional[Path] = None, fps: float = 35.0):
        self.image_path = image_path
        self.fps = fps
        self.stats = LinkStats()
        self._frame_id = 0
        self._img: Optional[np.ndarray] = None
        self._error: Optional[Exception] = None

    def start(self) -> None:
        if self.image_path and Path(self.image_path).exists():
            self._img = cv2.imread(str(self.image_path))
        if self._img is None:
            self._img = np.full((320, 240, 3), 40, dtype=np.uint8)
            cv2.ellipse(self._img, (120, 150), (45, 60), 0, 0, 360, (180, 165, 155), -1)
        self.stats = LinkStats(last_img_w=self._img.shape[1], last_img_h=self._img.shape[0])

    def stop(self) -> None:
        pass

    def __enter__(self) -> "MockRoiReceiver":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def error(self) -> Optional[Exception]:
        return self._error

    def send_command(self, key: str, value: object) -> bool:
        self.stats.commands_sent += 1
        return True

    def send_commands(self, items: list[tuple[str, object]]) -> int:
        self.stats.commands_sent += len(items)
        return len(items)

    def pop_latest_roi(self) -> Optional[ROIPacket]:
        assert self._img is not None
        time.sleep(1.0 / max(1.0, self.fps))
        h, w = self._img.shape[:2]
        rw, rh = min(140, w), min(140, h)
        rx, ry = (w - rw) // 2, (h - rh) // 2
        crop = self._img[ry : ry + rh, rx : rx + rw]
        ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 75])
        jpg = enc.tobytes() if ok else b""
        now = time.monotonic()
        self._frame_id = (self._frame_id + 1) & 0xFFFF
        self.stats.record_bytes(HEADER_SIZE + len(jpg), now)
        self.stats.roi_packets += 1
        self.stats.last_h7_fps = self.fps
        self.stats.last_h7_ms = int(1000.0 / self.fps)
        self.stats.last_face_count = 1
        self.stats.last_roi_bytes = len(jpg)
        self.stats.last_exp_us = 18000
        self.stats.last_gain_db = 4.5
        self.stats.last_luma_mean = 115
        return ROIPacket(
            version=2,
            pkt_type=PKT_FACE_ROI,
            frame_id=self._frame_id,
            face_idx=0,
            face_count=1,
            img_w=w,
            img_h=h,
            roi_x=rx,
            roi_y=ry,
            roi_w=rw,
            roi_h=rh,
            h7_fps=self.fps,
            h7_ms=int(1000.0 / self.fps),
            exp_us=18000,
            gain_db=4.5,
            luma_mean=115,
            h7_filter=0,
            jpeg_bytes=jpg,
            recv_ts=now,
        )

    def pop_latest_preview(self) -> Optional[ROIPacket]:
        return None

    def get_stats(self) -> LinkStats:
        return self.stats
