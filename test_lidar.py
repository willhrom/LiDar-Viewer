import unittest

from lidar import parse_nodes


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


if __name__ == "__main__":
    unittest.main()
