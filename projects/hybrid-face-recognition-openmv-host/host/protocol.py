"""Binary USB VCP protocol (FROI v2) shared between OpenMV H7 Plus and Host."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

MAGIC = b"FROI"
PROTO_VERSION = 2

PKT_HEARTBEAT = 0
PKT_FACE_ROI = 1
PKT_FULL_PREVIEW = 2

# 19 fields -> 38 bytes little-endian:
# magic(4s), version(B), pkt_type(B), frame_id(H), face_idx(B), face_count(B),
# img_w(H), img_h(H), rx(H), ry(H), rw(H), rh(H), fps_x10(H), h7_ms(H),
# jpg_len(I), exp_us(I), gain_db_x10(H), luma_mean(B), h7_filter(B)
HEADER_FMT = "<4sBBHBBHHHHHHHHIIHBB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_PAYLOAD_BYTES = 128 * 1024  # 128 KB sanity guard for QVGA/ROI JPEG

H7_FILTER_NAMES = {
    0: "Off",
    1: "CLAHE",
    2: "HistEq",
    3: "Sharp",
    4: "Den+CLAHE",
}


@dataclass(slots=True)
class ROIPacket:
    version: int
    pkt_type: int
    frame_id: int
    face_idx: int
    face_count: int
    img_w: int
    img_h: int
    roi_x: int
    roi_y: int
    roi_w: int
    roi_h: int
    h7_fps: float
    h7_ms: int
    exp_us: int
    gain_db: float
    luma_mean: int
    h7_filter: int
    jpeg_bytes: bytes
    recv_ts: float

    @property
    def roi(self) -> tuple[int, int, int, int]:
        return (self.roi_x, self.roi_y, self.roi_w, self.roi_h)


def pack_packet(
    pkt_type: int,
    frame_id: int,
    face_idx: int,
    face_count: int,
    img_w: int,
    img_h: int,
    roi: tuple[int, int, int, int],
    h7_fps: float,
    h7_ms: int,
    jpeg_bytes: bytes = b"",
    exp_us: int = 0,
    gain_db: float = 0.0,
    luma_mean: int = 0,
    h7_filter: int = 0,
) -> bytes:
    rx, ry, rw, rh = roi
    fps_x10 = max(0, min(65535, int(round(h7_fps * 10.0))))
    gain_x10 = max(0, min(65535, int(round(gain_db * 10.0))))
    hdr = struct.pack(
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
        fps_x10,
        max(0, min(65535, int(h7_ms))),
        len(jpeg_bytes),
        max(0, int(exp_us)) & 0xFFFFFFFF,
        gain_x10,
        max(0, min(255, int(luma_mean))),
        max(0, min(255, int(h7_filter))),
    )
    return hdr + jpeg_bytes


def unpack_header(raw: bytes) -> Optional[tuple]:
    """Unpack a 38-byte FROI v2 header; returns None if magic/version/length invalid."""
    if len(raw) != HEADER_SIZE:
        return None
    fields = struct.unpack(HEADER_FMT, raw)
    magic, version = fields[0], fields[1]
    jpg_len = fields[14]
    if magic != MAGIC or version != PROTO_VERSION or jpg_len > MAX_PAYLOAD_BYTES:
        return None
    return fields
