"""Talks to the Slamtec RPLIDAR C1 over its USB serial adapter."""
import math
import random
import threading
import time

import serial
from serial.tools import list_ports

import home
import thing

BAUD = 460800
STOP, SCAN, GET_INFO = b"\xa5\x25", b"\xa5\x20", b"\xa5\x50"
INFO_HEADER = bytes.fromhex("a55a1400000004")
SCAN_HEADER = bytes.fromhex("a55a0500004081")


class LidarError(Exception):
    """A problem worth showing to the user as it is."""


def available_ports():
    """Return [(device, description, kind)], with likely lidars first.

    kind is "lidar", "arduino" or "".
    """
    # 0x10C4 is Silicon Labs, which makes the CP210x USB adapter chip.
    kinds = {0x10C4: "lidar", 0x2341: "arduino"}
    ports = [(p.device, p.description or "", kinds.get(p.vid, ""))
             for p in list_ports.comports()]
    return sorted(ports, key=lambda p: ("lidar", "", "arduino").index(p[2]))


def parse_nodes(buf):
    """Remove complete 5-byte measurements from buf.

    Returns a list of (starts_new_turn, angle_deg, distance_mm).
    """
    out, i = [], 0
    while i + 5 <= len(buf):
        b = buf[i:i + 5]
        start, inverse = b[0] & 1, (b[0] >> 1) & 1
        angle = ((b[1] >> 1) | (b[2] << 7)) / 64.0
        if start == inverse or not b[1] & 1 or angle >= 361:
            i += 1  # out of step: slide along one byte
            continue
        out.append((bool(start), angle, (b[3] | (b[4] << 8)) / 4.0))
        i += 5
    del buf[:i]
    return out


class _Source:
    """Runs _run() in a thread. The window polls status, latest and turns."""

    def __init__(self):
        self.status = "connecting"   # connecting, scanning, error or closed
        self.message = ""
        self.info = ""
        self.latest = []             # newest full turn: [(angle_deg, distance_mm)]
        self.turns = 0
        self.scale, self.offset = 1.0, 0.0  # corrects distances, found by an accuracy check
        self.listener = None         # called with (start, end, points) for each turn
        self._turn_start = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join(2)

    def _publish(self, turn):
        if self.scale != 1.0 or self.offset:
            turn = [(a, max(0.0, d * self.scale + self.offset)) for a, d in turn]
        now, start = time.monotonic(), self._turn_start
        self._turn_start = now
        self.latest = turn
        self.turns += 1
        listener = self.listener
        if listener and start is not None:
            listener(start, now, turn)

    def _guarded(self):
        try:
            self._run()
            self.status = "closed"
        except LidarError as e:
            self.message, self.status = str(e), "error"
        except (serial.SerialException, OSError) as e:
            self.message = f"Lost the connection to the lidar. ({e})"
            self.status = "error"


class Lidar(_Source):
    def __init__(self, port):
        super().__init__()
        self.port = port

    def _run(self):
        try:
            ser = serial.Serial(self.port, BAUD, timeout=0.2, write_timeout=1)
        except (serial.SerialException, OSError) as e:
            raise LidarError(f"Couldn't open {self.port}. Close any other program "
                             f"using the lidar, then try again. ({e})") from e
        try:
            self._scan(ser)
        finally:
            try:
                ser.write(STOP)
                ser.flush()
                time.sleep(0.05)
            except (serial.SerialException, OSError):
                pass
            ser.close()

    def _wait_for(self, ser, header, timeout):
        buf, end = b"", time.monotonic() + timeout
        while time.monotonic() < end and not self._stop.is_set():
            buf = (buf + ser.read(1))[-len(header):]
            if buf == header:
                return True
        return False

    def _scan(self, ser):
        ser.dtr = False
        ser.write(STOP)
        time.sleep(0.1)
        ser.reset_input_buffer()

        ser.write(GET_INFO)
        if not self._wait_for(ser, INFO_HEADER, 3):
            if self._stop.is_set():
                return
            raise LidarError(f"{self.port} opened, but no lidar answered. "
                             "Check that you picked the right port.")
        info = ser.read(20)
        if len(info) == 20:
            self.info = f"Firmware {info[2]}.{info[1]:02d}"

        ser.write(SCAN)
        if not self._wait_for(ser, SCAN_HEADER, 5):
            if self._stop.is_set():
                return
            raise LidarError("The lidar answered but didn't start scanning. "
                             "Unplug it, plug it back in and try again.")
        self.status = "scanning"

        buf, turn = bytearray(), []
        last_data = time.monotonic()
        while not self._stop.is_set():
            data = ser.read(max(1, ser.in_waiting))
            if data:
                last_data = time.monotonic()
            elif time.monotonic() - last_data > 3:
                raise LidarError("The lidar stopped sending data. "
                                 "Check the cable and connect again.")
            buf += data
            for new_turn, angle, dist in parse_nodes(buf):
                if new_turn and turn:
                    self._publish(turn)
                    turn = []
                if dist > 0:  # 0 means nothing was detected
                    turn.append((angle, dist))


class DemoLidar(_Source):
    """A made-up 6 x 4 m room, for trying the app without a lidar."""

    table_deg = None    # set during a 3D demo scan
    SPIN_SECONDS = 20   # the demo's time for one circle
    _spin_start = None
    _walk_start = None

    def walk(self, on):
        """Pretend to be carried through a made-up home."""
        self._walk_start = time.monotonic() if on else None

    def spin(self, on):
        self._spin_start = time.monotonic() if on else None

    _thing_start = None

    def thing(self, on):
        """Pretend to look at a vase on a turntable."""
        self._thing_start = time.monotonic() if on else None

    def _spin_deg(self, when):
        t = (when - self._spin_start) / self.SPIN_SECONDS
        return 360 * (t + 0.01 * math.sin(2 * math.pi * 1.3 * t))  # a bit uneven

    def _run(self):
        self.info = "Simulated data"
        self.status = "scanning"
        while not self._stop.wait(0.1):
            if self._thing_start is not None:
                now = time.monotonic() - self._thing_start
                began = max(0.0, (self._turn_start or 0) - self._thing_start)
                self._publish(thing.pretend(began, now, lambda t: 18.0 * t))
                continue
            if self._walk_start is not None:
                now = time.monotonic() - self._walk_start
                began = max(0.0, (self._turn_start or 0) - self._walk_start)
                self._publish(home.turn(began, now))
                continue
            if self._spin_start is not None:
                now = time.monotonic()
                self._publish(self._vertical_slice(
                    self._spin_deg(self._turn_start or now), self._spin_deg(now)))
                continue
            if self.table_deg is not None:
                self._publish(self._vertical_slice(self.table_deg))
                continue
            sweep = 1.2 * math.sin(time.monotonic() / 2)
            turn = []
            for i in range(500):
                deg = i * 0.72
                x, y = math.sin(math.radians(deg)), math.cos(math.radians(deg))
                d = min(3 / max(abs(x), 1e-9), 2 / max(abs(y), 1e-9))
                along = x * sweep + y * 1.2          # a person walking past
                off = sweep ** 2 + 1.2 ** 2 - along ** 2
                if along > 0 and off < 0.04:
                    d = min(d, along - math.sqrt(0.04 - off))
                turn.append((deg, d * 1000 + random.gauss(0, 8)))
            self._publish(turn)

    @staticmethod
    def _vertical_slice(table_deg, end_deg=None):
        """The same room in 3D: 2.6 m high with a table-sized box in it."""
        boxes = [((-3, -2, -1.2), (3, 2, 1.4)), ((1.2, -0.6, -1.2), (2.2, 0.8, -0.4))]
        moved = 0 if end_deg is None else end_deg - table_deg
        turn = []
        for i in range(500):
            t = math.radians(table_deg + moved * i / 500)
            a = math.radians(i * 0.72)
            ray = (-math.sin(a) * math.sin(t), math.sin(a) * math.cos(t), math.cos(a))
            best = float("inf")
            for low, high in boxes:
                near, far = -1e9, 1e9
                for k in range(3):
                    v = ray[k] if abs(ray[k]) > 1e-9 else 1e-9
                    one, two = low[k] / v, high[k] / v
                    near, far = max(near, min(one, two)), min(far, max(one, two))
                if far >= max(near, 0):  # inside the room, outside the box
                    best = min(best, near if near > 0 else far)
            turn.append((i * 0.72, best * 1000 + random.gauss(0, 8)))
        return turn
