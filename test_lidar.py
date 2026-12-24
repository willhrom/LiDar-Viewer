import unittest

from cloud import build_cloud
from lidar import DemoLidar, parse_nodes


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


if __name__ == "__main__":
    unittest.main()
