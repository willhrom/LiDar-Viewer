"""Collects the lidar slices for a 3D scan, turned by the Arduino or by hand."""
import queue
import threading
import time

import serial

import spin
from lidar import LidarError

SERVO, STEP, SPIN = "servo", "step", "spin"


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
        if not self._ask(f"A {degrees:.2f}", "OK", 12) and not self.stop.is_set():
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
    SETTLE = 0.25       # seconds for the servo to stop shaking
    HAND_SETTLE = 0.5   # longer, because pressing the key can shake the desk
    HAND_TURNS = 3      # lidar turns to combine in each hand-turned slice

    def __init__(self, source, port, step, mode=SERVO, passes=1, earlier=None):
        """passes: how many times a servo goes across. Each pass stops in between the
        stops of the ones before. earlier: a finished servo scan to carry on from."""
        self.source, self.port = source, port   # port None: demo, or by hand
        self.mode = mode
        self.roll = None       # found by a spin scan: turns the floor level
        self.uneven = False    # a spin scan whose speed changed too much
        self.axis_mm = self.side_mm = 0.0  # found by a spin scan: how far off center
        self.recording = []    # a spin scan's raw turns
        self.circle = 0.0      # found by a spin scan: seconds per circle
        self.pace = getattr(source, "SPIN_SECONDS", 60)  # suggested, per circle
        self.started = 0.0     # when recording began
        self.target = 0        # the angle to turn to next, when by hand
        self.version = 0       # goes up whenever slices changes
        self._commands = queue.SimpleQueue()
        self.step = step
        done = earlier.passes if earlier else 0
        self.passes = min(done + passes, len(self.offsets(step))) if mode == SERVO else 1
        self.angles = [a + extra for extra in self.offsets(step)[done:self.passes]
                       for a in range(0, 180, step)]
        self.earlier = list(earlier.asked) if earlier else []
        self.slices = list(self.earlier)
        self.state, self.message = "starting", ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._guarded, daemon=True)

    @staticmethod
    def offsets(step):
        """Where each pass starts. Closer than half a degree, a servo can't tell."""
        return [part * step for part in (0, 0.5, 0.25, 0.75)[:4 if step > 1 else 2]]

    @property
    def can_fill(self):
        return (self.mode == SERVO and self.state == "done" and self.source is not None
                and self.passes < len(self.offsets(self.step)))

    def start(self):
        self._thread.start()

    def cancel(self, wait=False):
        self._stop.set()
        if wait:
            self._thread.join(2)

    @property
    def active(self):
        return self.state in ("starting", "waiting", "scanning", "recording",
                              "working")

    def capture(self):
        if self.state == "waiting":
            self.state = "scanning"
            self._commands.put("capture")
        elif self.state == "recording":
            self._commands.put("finish")

    def redo(self):
        """Drop the last hand-turned slice and go back to its angle."""
        if self.state == "waiting" and self.slices:
            self._commands.put("redo")

    def _guarded(self):
        try:
            self._run()
            self.state = "stopped" if self._stop.is_set() else "done"
        except LidarError as e:
            self.message, self.state = str(e), "error"
        except spin.SpinError as e:
            self.message, self.state = str(e), "error"
        except (serial.SerialException, OSError) as e:
            self.message = f"Lost the connection to the turntable. ({e})"
            self.state = "error"

    def _run(self):
        if self.mode == SPIN:
            self._run_spin()
        elif self.mode == STEP:
            self._run_by_hand()
        else:
            self._run_servo()

    def _run_spin(self):
        self.state = "waiting"
        if self._next_command() is None:
            return
        demo = hasattr(self.source, "spin")
        turns = self.recording

        def record(start, end, points):
            turns.append((start, end, points))

        self.started = time.monotonic()
        if demo:
            self.source.spin(True)
        self.source.listener = record
        self.state = "recording"
        try:
            while True:
                try:
                    self._commands.get(timeout=0.1)
                    break
                except queue.Empty:
                    pass
                if self._stop.is_set():
                    return
                if self.source.status != "scanning":
                    raise LidarError("The lidar disconnected during the scan.")
                spent = time.monotonic() - self.started
                if spent > 300 or demo and spent > self.pace * 1.12:
                    break
        finally:
            self.source.listener = None
            if demo:
                self.source.spin(False)
        self._work_out(turns)

    def _work_out(self, turns):
        self.state = "working"
        times, degrees, self.roll, self.circle = spin.solve(turns)
        degrees, self.axis_mm, self.side_mm = spin.straighten(
            turns, times, degrees, self.roll)
        self.uneven = spin.uneven(times, degrees)
        self.slices = spin.to_slices(turns, times, degrees)
        self.version += 1

    def _run_by_hand(self):
        demo = DemoTurntable(self.source) if hasattr(self.source, "table_deg") else None
        try:
            while len(self.slices) < len(self.angles):
                self.target = self.angles[len(self.slices)]
                self.state = "waiting"
                command = self._next_command()
                if command is None:
                    return
                if command == "redo":
                    self.slices.pop()
                    self.version += 1
                    continue
                if demo:
                    demo.turn_to(self.target)
                if self._stop.wait(self.HAND_SETTLE):
                    return
                points = self._fresh_turn(self.HAND_TURNS)
                if points is None:
                    return
                self.slices.append((self.target, points))
                self.version += 1
        finally:
            if demo:
                demo.close()

    def _next_command(self):
        while not self._stop.is_set():
            if self.source.status != "scanning":
                raise LidarError("The lidar disconnected during the scan.")
            try:
                return self._commands.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def _run_servo(self):
        table = (Turntable(self.port, self._stop) if self.port
                 else DemoTurntable(self.source))
        try:
            before = 999
            for angle in self.angles:
                if self._stop.is_set():
                    return
                if angle < before:
                    # Every pass goes the same way, so the servo's slack is the same too.
                    # Going back is a long move, and small servos lag behind.
                    table.turn_to(0)
                    if self._stop.wait(1.0):
                        return
                table.turn_to(angle)
                before = angle
                if self._stop.wait(self.SETTLE):
                    return
                self.state = "scanning"
                points = self._fresh_turn(2)
                if points is None:
                    return
                self.slices.append((angle, points))
                self.version += 1
            table.turn_to(0)
        finally:
            table.close()

    def _fresh_turn(self, count=1):
        """Return the points from the next count full turns."""
        # The turn in progress began before the lidar settled, so skip that one.
        seen, points = self.source.turns + 1, []
        for _ in range(count):
            end = time.monotonic() + 4
            while self.source.turns <= seen:
                if self._stop.wait(0.005):
                    return None
                if self.source.status != "scanning" or time.monotonic() > end:
                    raise LidarError("The lidar stopped sending data during the scan.")
            seen = self.source.turns
            points = points + self.source.latest
        return points


class SavedSteps(Scan):
    """A stepped scan read from a raw data file: [(asked angle, same, points), ...]."""

    def __init__(self, turns, name, mode):
        super().__init__(None, None, 5, mode)
        self.name = name
        self._saved = [(round(a, 2), points) for a, _, points in turns]

    def _run(self):
        self.slices = self._saved
        self.version += 1


class SavedScan(Scan):
    """A spin scan read from a raw data file instead of the lidar."""

    def __init__(self, turns, name):
        super().__init__(None, None, 5, SPIN)
        self.recording, self.name = turns, name

    def _run(self):
        self._work_out(self.recording)
