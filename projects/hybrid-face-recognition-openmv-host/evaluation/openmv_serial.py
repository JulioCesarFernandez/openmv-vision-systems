"""USB link with the OpenMV Cam H7 Plus over the MicroPython *raw REPL*.

Runs a script on the camera without the OpenMV IDE and returns its stdout line
by line. Shared by the FOV calibrator, the candidate runner and the
orchestrator.

    with OpenMVLink() as cam:
        for line in cam.run_script(code, timeout=10):
            ...

Notes
-----
* The OpenMV IDE keeps the port open in exclusive mode: close it first.
* ``run_script`` interrupts whatever is running (main.py included) with Ctrl-C,
  enters the raw REPL, sends the code in chunks and executes it with Ctrl-D.
* ``stop()`` sends Ctrl-C and goes back to the normal REPL. The camera does not
  reset, so main.py does not run again until the next power cycle.
"""
from __future__ import annotations

import os
import re
import struct
import time
from typing import Iterator, Optional

import serial
from serial.tools import list_ports

OPENMV_VIDS = {0x1209, 0x37C5}  # pid.codes (OpenMV) and the new OpenMV VID
OPENMV_PIDS = {0xABD1, 0xABD0}

CTRL_A, CTRL_B, CTRL_C, CTRL_D = b"\x01", b"\x02", b"\x03", b"\x04"


class OpenMVError(RuntimeError):
    pass


def find_openmv_port() -> Optional[str]:
    """Return the OpenMV serial port device (e.g. /dev/ttyACM0) or None."""
    candidates = []
    for p in list_ports.comports():
        desc = f"{p.description} {p.manufacturer or ''} {p.product or ''}".lower()
        if (p.vid in OPENMV_VIDS and (p.pid in OPENMV_PIDS or p.pid is None)) or "openmv" in desc:
            candidates.append(p.device)
    return sorted(candidates)[0] if candidates else None


def patch_constants(code: str, **values) -> str:
    """Rewrite top-level ``NAME = value`` constants in a MicroPython script."""
    for name, val in values.items():
        rep = repr(val)
        code, n = re.subn(rf"(?m)^({re.escape(name)}\s*=\s*)[^#\n]*", lambda m: m.group(1) + rep + "  ", code, count=1)
        if n == 0:
            code = f"{name} = {rep}\n" + code
    return code


class OpenMVLink:
    def __init__(self, port: Optional[str] = None, baudrate: int = 115200, read_timeout: float = 0.05):
        self.port = port or find_openmv_port()
        if not self.port:
            raise OpenMVError("No OpenMV camera detected on USB (VID 1209:ABD1).")
        self.baudrate = baudrate
        self.read_timeout = read_timeout
        self.ser: Optional[serial.Serial] = None
        self._buf = b""
        self.running = False

    # ------------------------------------------------------------------ setup
    def open(self) -> "OpenMVLink":
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.read_timeout, exclusive=True)
        except serial.SerialException as e:
            if "busy" in str(e).lower():
                raise OpenMVError(f"{self.port} is busy: close the OpenMV IDE or any other serial monitor.") from e
            raise OpenMVError(str(e)) from e
        return self

    def close(self) -> None:
        if self.ser is not None:
            try:
                if self.running:
                    self.stop()
            finally:
                self.ser.close()
                self.ser = None

    def __enter__(self) -> "OpenMVLink":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -------------------------------------------------------------- low level
    def _read_until(self, marker: bytes, timeout: float) -> bytes:
        assert self.ser is not None
        data = b""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            if chunk:
                data += chunk
                if marker in data:
                    return data
        raise OpenMVError(f"Timed out waiting for {marker!r}. Received: {data[-200:]!r}")

    def interrupt(self) -> None:
        assert self.ser is not None
        self.ser.write(b"\r" + CTRL_C + CTRL_C)
        time.sleep(0.15)
        self.ser.reset_input_buffer()

    def _recover_from_usbdbg(self) -> None:
        """If the OpenMV was left in IDE/USBDBG mode (12 Mbps), reset back to REPL."""
        if self.ser is not None:
            self.ser.close()
            self.ser = None
        dbg = serial.Serial(self.port, 12000000, timeout=0.5)
        try:
            dbg.write(struct.pack("<BBI", 0x30, 0x80, 12))
            resp = dbg.read(12)
            if len(resp) != 12:
                raise OpenMVError("OpenMV did not respond to REPL or USBDBG probe.")
            # USBDBG_SYS_RESET (0x30, 0x0C, 0) cleanly returns the camera to normal boot/REPL
            dbg.write(struct.pack("<BBI", 0x30, 0x0C, 0))
            dbg.flush()
        finally:
            dbg.close()
        time.sleep(2.0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6.0:
            if self.port and os.path.exists(self.port):
                break
            found = find_openmv_port()
            if found:
                self.port = found
                break
            time.sleep(0.2)
        time.sleep(0.5)
        self.open()

    def enter_raw_repl(self) -> None:
        assert self.ser is not None
        self.interrupt()
        self.ser.write(b"\r" + CTRL_A)
        try:
            self._read_until(b"raw REPL; CTRL-B to exit\r\n>", timeout=2.5)
        except OpenMVError:
            self._recover_from_usbdbg()
            self.interrupt()
            self.ser.write(b"\r" + CTRL_A)
            self._read_until(b"raw REPL; CTRL-B to exit\r\n>", timeout=3.0)

    def exec_raw(self, code: str, timeout: float = 5.0) -> str:
        """Run a short snippet to completion and return its stdout (raises on exception)."""
        self.enter_raw_repl()
        self._send_code(code)
        data = self._read_until(b"\x04>", timeout=timeout)
        self.ser.write(CTRL_B)  # type: ignore[union-attr]
        out, _, err = data.partition(b"\x04")  # "OK" was already consumed by _send_code
        err = err.rstrip(b"\x04>")
        if err.strip():
            raise OpenMVError(err.decode(errors="replace"))
        return out.decode(errors="replace")

    def _send_code(self, code: str) -> None:
        assert self.ser is not None
        payload = code.replace("\r\n", "\n").encode()
        for i in range(0, len(payload), 256):
            self.ser.write(payload[i:i + 256])
            time.sleep(0.01)
        self.ser.write(CTRL_D)
        resp = self.ser.read(2)
        t0 = time.monotonic()
        while len(resp) < 2 and time.monotonic() - t0 < 2.0:
            resp += self.ser.read(2 - len(resp))
        if resp != b"OK":
            raise OpenMVError(f"Raw REPL rejected the script: {resp!r}")

    # ------------------------------------------------------------- streaming
    def start_script(self, code: str) -> None:
        """Start a (possibly infinite) script; then read its output with ``lines()``."""
        self.enter_raw_repl()
        self._buf = b""
        self._send_code(code)
        self.running = True

    def lines(self, timeout: Optional[float] = None) -> Iterator[str]:
        """Yield stdout lines from the running script.

        Yields ``""`` periodically (every read_timeout without data) so the
        caller can stay responsive (GUI). Raises OpenMVError if the script ends
        with an exception, and stops cleanly when it ends normally.
        """
        assert self.ser is not None
        t0 = time.monotonic()
        while self.running:
            if timeout is not None and time.monotonic() - t0 > timeout:
                return
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            if chunk:
                self._buf += chunk
            # raw REPL end of execution: <stdout>\x04<stderr>\x04>
            if b"\x04" in self._buf:
                # Ensure the full <stderr>\x04> trailer has arrived before exiting
                t_err = time.monotonic()
                while self._buf.count(b"\x04") < 2 and time.monotonic() - t_err < 1.5:
                    more = self.ser.read(max(1, self.ser.in_waiting))
                    if more:
                        self._buf += more
                out, _, rest = self._buf.partition(b"\x04")
                for ln in out.split(b"\n"):
                    if ln.strip():
                        yield ln.decode(errors="replace").rstrip("\r")
                self.running = False
                err = rest.split(b"\x04")[0].decode(errors="replace").strip()
                self.ser.write(CTRL_B)
                if err:
                    raise OpenMVError(err)
                return
            emitted = False
            while b"\n" in self._buf:
                ln, self._buf = self._buf.split(b"\n", 1)
                emitted = True
                yield ln.decode(errors="replace").rstrip("\r")
            if not emitted and not chunk:
                yield ""

    def run_script(self, code: str, timeout: Optional[float] = None) -> Iterator[str]:
        self.start_script(code)
        try:
            yield from self.lines(timeout=timeout)
        finally:
            if self.running:
                self.stop()

    def stop(self) -> None:
        """Interrupt the running script and leave the raw REPL."""
        if self.ser is None:
            return
        self.ser.write(CTRL_C + CTRL_C)
        time.sleep(0.2)
        self.ser.write(CTRL_B)
        time.sleep(0.1)
        self.ser.reset_input_buffer()
        self.running = False
        self._buf = b""
