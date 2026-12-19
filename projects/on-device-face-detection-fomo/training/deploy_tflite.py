#!/usr/bin/env python3
"""Upload a .tflite model to OpenMV Cam H7 Plus Flash and verify ``tf.segment()``.

Usage
-----
  venv/bin/python training/deploy_tflite.py models/fomo_face_int8.tflite
  venv/bin/python training/deploy_tflite.py models/fomo_face_smoke.tflite --remote /fomo_smoke.tflite --bench-frames 20
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.openmv_serial import OpenMVLink  # noqa: E402


def upload_and_verify_tflite(
    local_path: Path,
    remote_path: str = "/fomo_face.tflite",
    bench_frames: int = 15,
    port: Optional[str] = None,
) -> str:
    raw = Path(local_path).read_bytes()
    expected_len = len(raw)
    expected_sha = hashlib.sha256(raw).hexdigest()[:12]
    print(f"[deploy] Uploading {local_path} ({expected_len} bytes, sha={expected_sha}) -> OpenMV:{remote_path}")

    with OpenMVLink(port=port) as cam:
        cam.exec_raw(f'f = open({remote_path!r}, "wb"); f.close()', timeout=5.0)
        chunk_size = 768
        for off in range(0, expected_len, chunk_size):
            b64 = base64.b64encode(raw[off : off + chunk_size]).decode("ascii")
            cmd = (
                f'import ubinascii\n'
                f'with open({remote_path!r}, "ab") as f:\n'
                f'    f.write(ubinascii.a2b_base64({b64!r}))\n'
            )
            cam.exec_raw(cmd, timeout=5.0)

        verify_code = f'''
import os, time, gc, sensor, image, tf
sz = os.stat({remote_path!r})[6]
print("FLASH_SIZE:", sz, "EXPECTED:", {expected_len})
assert sz == {expected_len}, "Size mismatch on flash!"

sensor.reset()
sensor.set_pixformat(sensor.GRAYSCALE)
sensor.set_framesize(sensor.QVGA)
sensor.set_transpose(False)
sensor.set_hmirror(True)
sensor.set_vflip(True)
sensor.skip_frames(n=5)

gc.collect()
net = tf.load({remote_path!r}, load_to_fb=True)
print("TF_LOAD_OK:", net)

t0 = time.ticks_ms()
n = {int(bench_frames)}
out_len = 0
max_p = 0.0
for _ in range(n):
    img = sensor.snapshot()
    res = net.classify(img)
    vals = res[0].output()
    out_len = len(vals)
    # odd indices = face probabilities across 12x12 grid
    p_face = max(vals[1::2]) if out_len >= 2 else 0.0
    if p_face > max_p:
        max_p = p_face
dt = max(1, time.ticks_diff(time.ticks_ms(), t0))
fps = n * 1000.0 / dt
print("TF_CLASSIFY_FOMO_OK: out_len=%d max_face_p=%.3f FPS=%.2f MEM_FREE=%d" % (out_len, max_p, fps, gc.mem_free()))
tf.free_from_fb()
'''
        out = cam.exec_raw(verify_code, timeout=25.0)
    print(out.strip())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="Local path to .tflite model")
    ap.add_argument("--remote", default="/fomo_face.tflite", help="Destination path on OpenMV Flash")
    ap.add_argument("--bench-frames", type=int, default=15)
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    upload_and_verify_tflite(
        local_path=Path(args.model),
        remote_path=args.remote,
        bench_frames=args.bench_frames,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
