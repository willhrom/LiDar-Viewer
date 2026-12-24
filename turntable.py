"""Drives the Arduino turntable and collects one lidar slice per step."""
import threading
import time

import serial

from lidar import LidarError


class Turntable:
    def __init__(self, port, stop):
        self.stop = stop
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.2, write_timeout=2)
        except (serial.SerialException, OSError) as e:
            raise LidarError(f"Couldn't open {port}. Close the Arduino IDE's Serial "
                             f"Monitor, then try again. ({e})") from e
        try:
            for _ in range(5):  # some boards restart when the port opens
                if self._ask("ID", "C1TURN", 1.2) or stop.is_set():
                    return
            raise LidarError(f"No turntable answered on {port}. Upload turntable.ino "
                             "to the Arduino and check the port.")
        except BaseException:
            self.ser.close()
            raise

    def _ask(self, command, reply, timeout):
        self.ser.reset_input_buffer()
        self.ser.write(command.encode("ascii") + b"\n")
        buf, end = b"", time.monotonic() + timeout
        while time.monotonic() < end and not self.stop.is_set():
            buf += self.ser.read(max(1, self.ser.in_waiting))
            if any(line.startswith(reply.encode("ascii"))
                   for line in buf.split(b"\n")[:-1]):
                return True
        return False

    def turn_to(self, degrees):
        if not self._ask(f"A {degrees:.1f}", "OK", 12) and not self.stop.is_set():
            raise LidarError("The turntable stopped answering. Check the Arduino's USB "
                             "cable, and power the servo from its own 5 V supply.")

    def close(self):
        self.ser.close()


class DemoTurntable:
    def __init__(self, lidar):
        self.lidar = lidar

    def turn_to(self, degrees):
        self.lidar.table_deg = degrees

    def close(self):
        self.lidar.table_deg = None


class Scan:
    """One 3D scan, run in a thread. The window polls state and slices."""
    SETTLE = 0.15  # seconds for the servo to stop shaking

    def __init__(self, source, port, step):
        self.source, self.port = source, port   # port None means demo
        self.angles = list(range(0, 180, step))
        self.slices = []
        self.state, self.message = "starting", ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self._thread.start()

    def cancel(self, wait=False):
        self._stop.set()
        if wait:
            self._thread.join(2)

    @property
    def active(self):
        return self.state in ("starting", "scanning")

    def _guarded(self):
        try:
            self._run()
            self.state = "stopped" if self._stop.is_set() else "done"
        except LidarError as e:
            self.message, self.state = str(e), "error"
        except (serial.SerialException, OSError) as e:
            self.message = f"Lost the connection to the turntable. ({e})"
            self.state = "error"

    def _run(self):
        table = (Turntable(self.port, self._stop) if self.port
                 else DemoTurntable(self.source))
        try:
            for angle in self.angles:
                if self._stop.is_set():
                    return
                table.turn_to(angle)
                if self._stop.wait(self.SETTLE):
                    return
                self.state = "scanning"
                points = self._fresh_turn()
                if points is None:
                    return
                self.slices.append((angle, points))
            table.turn_to(0)
        finally:
            table.close()

    def _fresh_turn(self):
        # The turn in progress began before the servo settled, so skip that one.
        wanted, end = self.source.turns + 2, time.monotonic() + 4
        while self.source.turns < wanted:
            if self._stop.wait(0.005):
                return None
            if self.source.status != "scanning" or time.monotonic() > end:
                raise LidarError("The lidar stopped sending data during the scan.")
        return self.source.latest
