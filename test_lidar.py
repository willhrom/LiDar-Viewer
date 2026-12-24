import time
import unittest

from cloud import build_cloud
from lidar import DemoLidar, parse_nodes
import spin
from turntable import STEP, Scan


def node(start, angle, dist):
    q, d = int(angle * 64), int(dist * 4)
    return bytes([(47 << 2) | (1 if start else 2), ((q & 127) << 1) | 1,
                  q >> 7, d & 255, d >> 8])


class ParseTest(unittest.TestCase):
    def test_reads_angle_and_distance(self):
        buf = bytearray(node(True, 90, 1500) + node(False, 180.5, 250))
        self.assertEqual(parse_nodes(buf), [(True, 90, 1500), (False, 180.5, 250)])
        self.assertEqual(len(buf), 0)

    def test_keeps_partial_measurement(self):
        whole = node(False, 45, 1000)
        buf = bytearray(whole[:3])
        self.assertEqual(parse_nodes(buf), [])
        buf += whole[3:]
        self.assertEqual(parse_nodes(buf), [(False, 45, 1000)])

    def test_recovers_from_stray_bytes(self):
        buf = bytearray(b"\x00\xff" + node(False, 45, 1000))
        self.assertEqual(parse_nodes(buf), [(False, 45, 1000)])


class CloudTest(unittest.TestCase):
    def test_directions(self):
        c = build_cloud([(0, [(0, 1000), (90, 2000)]), (90, [(90, 2000)])])
        for got, want in zip(c, [(0, 0, 1), (0, 2, 0), (-2, 0, 0)]):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w)

    def test_offset_and_near_filter(self):
        c = build_cloud([(0, [(0, 1000), (10, 50)])], offset_mm=100)
        self.assertEqual(c.shape, (1, 3))
        self.assertAlmostEqual(c[0][0], 0.1)

    def test_demo_room_has_the_right_size(self):
        c = build_cloud([(t, DemoLidar._vertical_slice(t)) for t in range(0, 180, 3)])
        for size, want in zip(c.max(axis=0) - c.min(axis=0), (6, 4, 2.6)):
            self.assertAlmostEqual(size, want, delta=0.12)


class HandScanTest(unittest.TestCase):
    def wait(self, scan, state, count):
        end = time.monotonic() + 10
        while (scan.state, len(scan.slices)) != (state, count):
            self.assertLess(time.monotonic(), end, scan.state)
            time.sleep(0.01)

    def test_capture_redo_and_finish(self):
        lidar = DemoLidar()
        lidar.start()
        scan = Scan(lidar, None, 60, STEP)
        scan.HAND_SETTLE = 0.05
        scan.start()
        try:
            self.wait(scan, "waiting", 0)
            scan.capture()
            scan.capture()  # a double press must not capture twice
            self.wait(scan, "waiting", 1)
            self.assertEqual(scan.target, 60)
            scan.redo()
            self.wait(scan, "waiting", 0)
            self.assertEqual(scan.target, 0)
            for count, state in ((1, "waiting"), (2, "waiting"), (3, "done")):
                scan.capture()
                self.wait(scan, state, count)
            self.assertEqual([a for a, _ in scan.slices], [0, 60, 120])
            self.assertEqual(len(scan.slices[0][1]), 1500)
        finally:
            scan.cancel(wait=True)
            lidar.close()


class SpinTest(unittest.TestCase):
    def spin(self, degrees_at, count):
        """Simulate a spin; the lidar's zero mark is 40 degrees from vertical."""
        turns = []
        for k in range(count):
            t = k * 0.1
            points = DemoLidar._vertical_slice(degrees_at(t), degrees_at(t + 0.1))
            turns.append((t, t + 0.1, [((a - 40) % 360, d) for a, d in points]))
        return turns

    def test_finds_speed_and_which_way_is_up(self):
        turns = self.spin(lambda t: 12 * t, 340)
        times, degrees, roll, circle = spin.solve(turns)
        self.assertAlmostEqual(circle, 30, delta=0.5)
        self.assertAlmostEqual(roll, 40, delta=1)
        c = build_cloud(spin.to_slices(turns, times, degrees), roll=roll)
        for size, want in zip(sorted(c.max(axis=0) - c.min(axis=0)), (2.6, 4, 6)):
            self.assertAlmostEqual(size, want, delta=0.25)

    def test_follows_a_spin_that_slows_down(self):
        # It loses about a quarter of its speed. A spin that drops to half speed is
        # beyond what the solver can follow, so uneven() has to flag that one.
        real = lambda t: 14 * t - 0.05 * t * t
        times, degrees, _, _ = spin.solve(self.spin(real, 325))
        error = degrees - [real(t) - real(times[0]) for t in times]
        self.assertLess(abs(error).max(), 6)
        self.assertFalse(spin.uneven(times, degrees))

    def test_flags_a_very_uneven_spin(self):
        times, degrees, _, _ = spin.solve(self.spin(lambda t: 14 * t - 0.09 * t * t, 385))
        self.assertTrue(spin.uneven(times, degrees))

    def test_rejects_a_lidar_that_is_not_turning(self):
        with self.assertRaises(spin.SpinError):
            spin.solve(self.spin(lambda t: 30, 200))


if __name__ == "__main__":
    unittest.main()
