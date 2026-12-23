"""DMX outputs.

* EnttecPro  - Enttec DMX USB Pro and compatibles (DMXking ultraDMX, "USB Pro" clones).
               Easiest + most reliable: the box does the DMX timing itself.
* OpenDmx    - cheap FTDI-chip dongles (Enttec Open DMX and most $20-40 "USB to DMX"
               cables). The computer does the timing, so it can flicker on a busy PC.
* ArtNet     - DMX over the network, to an Art-Net node or wireless DMX box.
* NullOutput - nothing (visualizer only).
"""

from __future__ import annotations

import socket
import struct
import threading
import time


class DmxOutput:
    name = "none"
    problem: str | None = None   # what's wrong right now, in plain words (the visualizer shows it), or None

    def send(self, universes: dict[int, bytearray]):
        pass

    def close(self):
        pass

    def _set_problem(self, text: str | None, fixed: str = ""):
        """Say it once when something breaks and once when it's back, not 40 times a second."""
        was, self.problem = self.problem, text
        if text and not was:
            print(f"  ! {text}")
        elif was and not text:
            print(f"  {fixed}")


class NullOutput(DmxOutput):
    pass


class SerialOutput(DmxOutput):
    """USB dongles. Writes from its own thread so a slow write never stalls the show. If the dongle drops out
    (unplugged, driver hiccup) it says so and keeps trying to reopen it."""

    RETRY_S = 1.0
    serial_args: dict = {}

    def __init__(self, port: str, fps: float):
        self.port = port
        self.ser = self._open()
        self._data = bytearray(512)
        self._lock = threading.Lock()
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._period = 1.0 / max(1.0, fps)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _open(self):
        import serial  # pyserial

        return serial.Serial(self.port, timeout=1, write_timeout=1, **self.serial_args)

    def _write(self, data: bytes):
        raise NotImplementedError

    def _wait_for_frame(self) -> bool:
        return True

    def send(self, universes):
        with self._lock:
            self._data[:] = universes.get(0, bytearray(512))[:512].ljust(512, b"\x00")
        self._dirty.set()

    def _write_latest(self):
        self._dirty.clear()
        with self._lock:
            data = bytes(self._data)
        self._write(data)

    def _loop(self):
        while not self._stop.is_set():
            if not self._wait_for_frame():
                continue
            t0 = time.perf_counter()
            try:
                if self.ser is None:
                    self.ser = self._open()
                self._write_latest()
                self._set_problem(None, f"DMX dongle on {self.port} is back.")
            except Exception as e:  # noqa: BLE001 - pyserial raises all sorts when a dongle is pulled
                self._drop_port()
                self._set_problem(f"Lost the DMX dongle on {self.port}, so the lights aren't updating. "
                                  f"Check the USB cable (still retrying). [{e}]")
                self._dirty.set()
                self._stop.wait(self.RETRY_S)
                continue
            dt = time.perf_counter() - t0
            if dt < self._period:
                time.sleep(self._period - dt)

    def _drop_port(self):
        ser, self.ser = self.ser, None
        try:
            if ser is not None:
                ser.close()
        except Exception:  # noqa: BLE001 - it's already gone
            pass

    def close(self):
        self._stop.set()
        self._dirty.set()
        self._t.join(timeout=3)
        if self.ser is not None and not self._t.is_alive():
            try:
                self._write_latest()   # the last frame sent is "lights off": make sure it gets out
            except Exception:  # noqa: BLE001
                pass
        self._drop_port()


class EnttecPro(SerialOutput):
    name = "enttec_pro"
    serial_args = {"baudrate": 57600}

    def __init__(self, port: str, fps: float = 40):
        super().__init__(port, fps)

    @staticmethod
    def packet(data: bytes) -> bytes:
        payload = b"\x00" + bytes(data[:512]).ljust(512, b"\x00")  # start code 0 + 512 slots
        n = len(payload)
        return bytes([0x7E, 6, n & 0xFF, n >> 8]) + payload + b"\xE7"

    def _wait_for_frame(self) -> bool:
        return self._dirty.wait(timeout=0.5)   # the box repeats the last frame by itself, so only send new ones

    def _write(self, data):
        self.ser.write(self.packet(data))


class OpenDmx(SerialOutput):
    """Bit-banged DMX through an FTDI serial chip: 250 kbaud 8N2 with a break before each frame."""

    name = "open_dmx"
    serial_args = {"baudrate": 250000, "bytesize": 8, "parity": "N", "stopbits": 2}

    def __init__(self, port: str, fps: float = 30):
        super().__init__(port, fps)

    def _write(self, data):
        self.ser.break_condition = True
        time.sleep(0.0001)           # >= 88 us break
        self.ser.break_condition = False
        time.sleep(0.00001)          # mark after break
        self.ser.write(b"\x00" + data)
        self.ser.flush()


class ArtNet(DmxOutput):
    name = "artnet"
    PORT = 6454

    def __init__(self, host: str = "255.255.255.255", first_universe: int = 0):
        self.host = host
        self.first = first_universe
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.seq = 0

    @staticmethod
    def packet(universe: int, data: bytes, seq: int = 0) -> bytes:
        data = bytes(data[:512])
        if len(data) % 2:
            data += b"\x00"
        return (b"Art-Net\x00" + struct.pack("<H", 0x5000) + struct.pack(">H", 14)
                + bytes([seq & 0xFF, 0]) + struct.pack("<H", universe & 0x7FFF)
                + struct.pack(">H", len(data)) + data)

    def send(self, universes):
        self.seq = self.seq % 255 + 1
        error = None
        for u, data in universes.items():
            try:
                self.sock.sendto(self.packet(self.first + u, data, self.seq), (self.host, self.PORT))
            except OSError as e:
                error = e
        if error:
            self._set_problem(f"Can't send Art-Net to {self.host}, so the lights aren't updating. "
                              f"Check the network cable / Wi-Fi. [{error}]")
        else:
            self._set_problem(None, "Art-Net is back.")

    def close(self):
        self.sock.close()


def make_output(cfg: dict) -> DmxOutput:
    kind = cfg.get("type", "none")
    if kind == "enttec_pro":
        return EnttecPro(cfg.get("port", "COM3"), fps=float(cfg.get("fps", 40)))
    if kind == "open_dmx":
        return OpenDmx(cfg.get("port", "COM3"), fps=min(30, cfg.get("fps", 30)))
    if kind == "artnet":
        return ArtNet(cfg.get("host", "255.255.255.255"), int(cfg.get("universe", 0)))
    if kind in ("none", "", None):
        return NullOutput()
    raise ValueError(f"unknown output type '{kind}' (use enttec_pro, open_dmx, artnet or none)")


def build_universes(fixtures, states, t: float) -> dict[int, bytearray]:
    unis: dict[int, bytearray] = {}
    for f, st in zip(fixtures, states):
        buf = unis.setdefault(f.universe, bytearray(512))
        vals = f.render(st, t)
        start = f.address - 1
        for i, v in enumerate(vals):
            if 0 <= start + i < 512:
                buf[start + i] = max(0, min(255, v))
    return unis
