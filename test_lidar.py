import hashlib
import io
import os
import tempfile
import time
import unittest
from unittest import mock

from cloud import build_cloud
from lidar import DemoLidar, parse_nodes
import numpy as np

import clean
import cloud
import engine
import laps
import locate
import merge
import progress
import refine
import report
import room
import settle
import home
import shape
import spin
import thing
import turntable
import updates
import walk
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


class RoomTest(unittest.TestCase):
    def test_demo_room_becomes_four_walls_and_a_box(self):
        c = build_cloud([(t, DemoLidar._vertical_slice(t)) for t in range(0, 180)])
        r = room.build(c)
        long = [w for w in r["walls"] if abs(w[2] - w[0]) + abs(w[3] - w[1]) > 1.5]
        self.assertEqual(len(long), 4)
        self.assertAlmostEqual(r["ceiling"] - r["floor"], 2.6, delta=0.1)
        self.assertTrue(all(1 < x < 2.4 and -0.8 < y < 1 for x, y, _ in r["things"]))
        self.assertGreater(len(r["things"]), 10)
        self.assertEqual([p[0] for p in room.meshes(r)], ["Floor", "Walls", "Furniture"])


class MergeTest(unittest.TestCase):
    def test_a_pose_can_be_undone(self):
        points, pose = np.random.default_rng(0).normal(size=(50, 3)), (37.0, 1.0, -2.0, 0.3)
        np.testing.assert_allclose(merge.unplace(merge.place(points, pose), pose), points, atol=1e-9)
        self.assertGreater(merge.shared(points, points + 0.001), 0.8)

    def test_finds_a_scan_that_was_moved(self):
        c = build_cloud([(t, DemoLidar._vertical_slice(t)) for t in range(0, 180)])
        moved = merge.place(c, (-70, 0, 0, 0))
        old, new = merge.Outline(c), merge.Outline(moved)
        fits = merge.find_poses([(old, (0, 0, 0, 0))], new)
        # This plain rectangle looks much the same turned half way round.
        self.assertFalse(merge.is_sure(fits))
        back = merge.place(moved, fits[0][1])
        self.assertLess(abs(back - c).max(), 0.15)


class EngineTest(unittest.TestCase):
    def test_recordings_make_a_map_that_can_be_saved(self):
        turns = SpinTest().spin(lambda t: 12 * t, 340)
        data = cloud.recording_bytes(turns)
        app = engine.Engine(remember=False)
        try:
            app.open_file(data, "one.npz")
            app.open_file(data, "two.npz")
            end = time.monotonic() + 180
            while app.busy and time.monotonic() < end:
                time.sleep(0.05)
            state = app.state()
            self.assertEqual((state["scans"], state["scan"]), (2, None))
            self.assertAlmostEqual(app.room()["area"], 24, delta=2)
            self.assertIn("sq ft", app.export("svg")[1].decode())
            self.assertEqual(app.export("npz")[1][:2], b"PK")
            before = app.points()
            app.set_adjust({"reverse": True})
            app.set_adjust({"reverse": False})
            self.assertEqual(before, app.points())
            app.set_notes({"items": [{"name": "Desk", "x": 0, "y": 0, "w": 1.2, "d": 0.6,
                                      "h": 0.7, "turn": 10}]})
            saved = app.export("project")[1]
            self.assertIn("Desk", app.export("svg")[1].decode())
            self.assertIn(b"AC1009", app.export("dxf")[1])
            name, pdf = app.report({"title": "Den (north)", "paintPrice": "40"})
            self.assertEqual((name, pdf[:5], pdf[-6:]), ("room-report.pdf", b"%PDF-", b"%%EOF\n"))
            self.assertIn(rb"(Den \(north\))", pdf)
            with self.assertRaises(engine.UserError):
                app.report({"coats": "many"})
            app.keep_before()
            app.remove_last()
            self.assertEqual(app.state()["scans"], 1)
            app.open_file(saved, "saved.c1map")
            self.assertEqual((app.state()["scans"], app.notes["items"][0]["name"]), (2, "Desk"))
            self.assertGreater(len(app.changes()), 100_000)
            with self.assertRaises(engine.UserError):
                app.open_file(b"not a recording", "x")
        finally:
            app.close()


class WalkTest(unittest.TestCase):
    def test_walk_makes_a_square_map_with_gaps_for_doorways(self):
        rng = np.random.default_rng(1)
        walker, t = walk.Walker(), 0.0
        while t < home.SECONDS:
            self.assertTrue(walker.add(home.turn(t, t + 0.1, rng=rng)))
            t += 0.1
        self.assertGreater(walker.loops, 0)
        walker.finish()
        path = np.array(walker.path)[:, :2]
        r = room.build_flat(walker.scans(), cells=walker.walls(),
                            open_floor=walker.open_floor(), path=path)
        long = max(np.hypot(w[2] - w[0], w[3] - w[1]) for w in r["walls"])
        self.assertLess(long, 11.3)          # a wall doesn't run on across the gaps
        for x1, y1, x2, y2 in r["walls"]:
            self.assertLess(min(abs(x2 - x1), abs(y2 - y1)), 0.05)
        self.assertEqual(r["openings"], [])     # and no doors are guessed

    def test_the_person_carrying_it_does_not_hold_the_map_back(self):
        rng = np.random.default_rng(4)
        walker, t, truth = walk.Walker(), 0.0, []
        while t < home.SECONDS:
            t += 0.1
            turn = [(a, 450.0 + 30 * np.sin(a / 9)) if 150 < a < 225 else (a, d)
                    for a, d in home.turn(t - 0.1, t, noise=0.005, rng=rng)]
            self.assertTrue(walker.add(turn))
            truth.append([float(v) for v in home.pose(t)])
        walker.finish()
        path = np.array([walk.between(walker.path[0], p) for p in walker.path])
        real = np.array([walk.between(np.array(truth[0]), np.array(p)) for p in truth])
        self.assertLess(np.hypot(*(path - real)[:, :2].T).max(), 0.2)

    def test_light_through_a_wall_of_windows_is_not_floor(self):
        # A 5 x 6 m room. Its right side is posts at x = 5 with open gaps, and the lidar
        # saw a fan of strips through them. Below the posts that wall is solid.
        walls = [(0, 0, 5, 0), (5, 0, 5, 1.5), (0, 6, 5, 6), (0, 0, 0, 6)]
        posts = [np.column_stack((np.full(6, 5.0), y + np.arange(6) * 0.05))
                 for y in (0.0, 0.3, 0.6, 0.9, 1.2, 2.4, 3.6, 4.8, 5.7)]
        path = np.column_stack((np.full(40, 2.0), np.linspace(1, 5, 40)))
        found = room.broken_walls(np.concatenate(posts), walls, path)
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0], (5, 1.5, 5, 6), atol=0.15)
        x, y = np.meshgrid(np.arange(0.05, 9, 0.1), np.arange(0.05, 6, 0.1), indexing="ij")
        seen = (x < 4.9) | (np.abs(y - 3) % 0.9 < 0.4)
        opened = np.column_stack((x[seen], y[seen], np.full(seen.sum(), 9)))
        grid, _ = room.walked_floor(opened, walls + found, path)
        self.assertAlmostEqual(grid.sum() * 0.01, 30, delta=1.5)
        # Someone walked out between the posts, so it isn't a wall.
        out = np.concatenate((path, np.column_stack((np.linspace(2, 7, 40), np.full(40, 3.0)))))
        self.assertEqual(room.broken_walls(np.concatenate(posts), walls, out), [])

    def test_finds_a_window(self):
        slices = []
        for table in range(0, 180):
            points = []
            for a, d in DemoLidar._vertical_slice(table):
                x, y, z = build_cloud([(table, [(a, d)])])[0]
                # A window in the wall at x = 3, with garden beyond it.
                if x > 2.9 and -1 < y < 0.4 and -0.2 < z < 0.8:
                    d *= 2
                points.append((a, d))
            slices.append((table, points))
        r = room.build(build_cloud(slices))
        windows = [o for o in r["openings"] if o["kind"] == "window"]
        self.assertEqual(len(windows), 1)
        self.assertAlmostEqual(windows[0]["high"] - windows[0]["low"], 1.0, delta=0.25)


class ReportTest(unittest.TestCase):
    def test_paint_and_flooring_for_a_known_room(self):
        # 4 x 3 m and 2.5 m high, seen from inside, with one 1 x 1 m window.
        box = [(0, 0), (4, 0), (4, 3), (0, 3)]
        made = {"walls": [(*a, *b) for a, b in zip(box, box[1:] + box[:1])], "things": [],
                "outlines": [((2, 1.5), box)], "floor": 0.0, "ceiling": 2.5, "area": 12.0,
                "flat": False, "openings": [{"kind": "window", "line": (1, 0, 2, 0), "low": 1.0,
                                             "high": 2.0, "wall": 0}]}
        q = report.quantities(made)
        self.assertEqual([w["sides"] for w in q["walls"]], [1, 1, 1, 1])
        self.assertAlmostEqual(q["paint"], 34)
        self.assertAlmostEqual(q["trim"], 14)
        rows = report.estimates(q, "ft", 2, 350, 10, 40, 0)
        self.assertEqual(rows[0][1], "3 gallons")     # 366 sq ft x 2 / 350 = 2.1
        self.assertEqual(rows[0][3], 120)
        self.assertEqual(rows[1][1], "142 sq ft")     # 129.2 sq ft plus 10%
        self.assertEqual(report.names(28)[-2:], ["AA", "AB"])


class ProgressTest(unittest.TestCase):
    def test_shares_of_a_job_add_up_and_never_go_back(self):
        seen = []
        part = lambda: progress._here.job["part"]
        with progress.job("Work"):
            with progress.span(0, 0.5):
                for _ in progress.steps("abcd"):
                    progress.at(0.5)
                    seen.append(part())
            with progress.job("Inside"):            # doesn't get a bar of its own
                self.assertEqual(len(progress._jobs), 1)
            progress.at(0.2)
            self.assertEqual(part(), 0.5)
        self.assertEqual(seen, [0.0625, 0.1875, 0.3125, 0.4375])
        self.assertEqual(progress._jobs, [])
        progress.at(0.5)                            # nothing running: nothing happens


class MarkTest(unittest.TestCase):
    def test_an_area_can_lie_on_a_wall(self):
        wall = {"kind": "area", "points": [[1, 0, 0], [1, 3, 0], [1, 3, 2], [1, 0, 2]]}
        floor = {"kind": "area", "points": [[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1]]}
        self.assertEqual(report.mark_text(wall, "m"), report.mark_text(floor, "m"))
        self.assertIn("6", report.mark_text(wall, "m"))


class ObjectTest(unittest.TestCase):
    def turns(self, shape, roll=0.0, count=560, spin=lambda t: 20 * t):
        rng = np.random.default_rng(3)
        return [(k * 0.1, k * 0.1 + 0.1, thing.pretend(k * 0.1, k * 0.1 + 0.1, spin, shape,
                                                       roll=roll, rng=rng))
                for k in range(count)]

    def test_measures_a_box(self):
        size = thing.solve(self.turns("box"))["size"]
        for name, want in (("width", 0.18), ("depth", 0.10), ("height", 0.14)):
            self.assertAlmostEqual(size[name], want, delta=0.016)
        self.assertAlmostEqual(size["volume"], 0.00252, delta=0.0004)

    def test_works_with_the_lidar_on_its_other_side(self):
        turns = [(s, e, [((360 - a) % 360, d) for a, d in p]) for s, e, p in self.turns("vase")]
        made = thing.solve(turns)
        self.assertAlmostEqual(made["size"]["height"], 0.22, delta=0.015)
        self.assertAlmostEqual(made["axis"], 0.45, delta=0.01)

    def test_explains_what_is_wrong(self):
        with self.assertRaisesRegex(thing.ThingError, "Nothing seemed to turn"):
            thing.solve(self.turns("box", spin=lambda t: 0 * t))
        with self.assertRaisesRegex(thing.ThingError, "at least twice"):
            thing.solve(self.turns("box", count=150))

    def test_saves_and_opens(self):
        app = engine.Engine(remember=False)
        try:
            app.open_file(cloud.recording_bytes(self.turns("vase"), "object"), "object.npz")
            while app.busy:
                time.sleep(0.02)
            self.assertTrue(app.state()["object"], app.note)
            name, data = app.export("stl")
            self.assertEqual((name, len(data)), ("object.stl", 84 + 50 * int.from_bytes(
                data[80:84], "little")))
            app.open_file(app.export("project")[1], "x.c1map")
            self.assertEqual(app.export("npz")[0], "object.npz")
            with self.assertRaises(engine.UserError):
                app.room()
        finally:
            app.close()


class CleanTest(unittest.TestCase):
    def test_removes_strays_and_flattens_walls(self):
        rng = np.random.default_rng(2)
        c = build_cloud([(t, DemoLidar._vertical_slice(t)) for t in range(0, 180)])
        c = c + rng.normal(0, 0.012, c.shape)
        strays = np.column_stack((rng.uniform(3.6, 9, 300), rng.uniform(-6, 6, 300),
                                  rng.uniform(-1, 1, 300)))
        made = room.build(c)
        out = clean.clean([(np.concatenate((c, strays)), (0.0, 0.0))], made)
        self.assertLess(out[:, 0].max(), 3.4)
        self.assertGreater(len(out), 8000)

        def fuzz(p):
            wall = p[(p[:, 0] < -2.85) & (np.abs(p[:, 1]) < 1.7) & (np.abs(p[:, 2]) < 1)]
            return wall[:, 0].std()
        self.assertLess(fuzz(out), 0.4 * fuzz(c))


class ServoTest(unittest.TestCase):
    def test_finds_up_and_how_far_a_weak_servo_turned(self):
        # Asked for 0 to 179 degrees, but it only reached 85 percent of each. The lidar's
        # zero mark points sideways, and a table hides everything below it.
        slices = []
        for asked in range(180):
            points = [((a - 90) % 360, 40 if 100 < a < 260 else d)
                      for a, d in DemoLidar._vertical_slice(asked * 0.85)]
            slices.append((float(asked), float(asked), points))
        app = engine.Engine(remember=False)
        try:
            app.open_file(cloud.recording_bytes(slices, "servo"), "servo.npz")
            while app.busy:
                time.sleep(0.02)
            self.assertIn("instead of 180", app.note)
            self.assertAlmostEqual(app.adjust["roll"], 90, delta=1)
            c = app.own_cloud()
            self.assertAlmostEqual(np.percentile(c[:, 2], 99), 1.4, delta=0.05)
            self.assertAlmostEqual(app.scan.slices[-1][0] - app.scan.slices[0][0], 152, delta=6)
            self.assertEqual(app.export("npz")[1][:2], b"PK")
            app.set_adjust({"reverse": True})
            self.assertAlmostEqual(abs(app.own_cloud() - c * [-1, 1, 1]).max(), 0)
        finally:
            app.close()


class SecondPassTest(unittest.TestCase):
    def test_two_passes_are_lined_up_and_interleaved(self):
        # The second pass stops in between, and started 1.5 degrees off.
        def turn(angles, off):
            return [(a, DemoLidar._vertical_slice(a + off)) for a in angles]
        one = turn(range(0, 180, 3), 0)
        both, moved = settle.line_up(one + turn(np.arange(1.5, 180, 3), 1.5))
        self.assertAlmostEqual(moved[0], 1.5, delta=0.3)
        self.assertEqual(len(both), 120)
        self.assertTrue((np.diff([a for a, _ in both]) >= 0).all())
        self.assertEqual(settle.line_up(one), ([(float(a), p) for a, p in one], []))

    def test_filling_in_keeps_the_map(self):
        app = engine.Engine(remember=False)
        turntable.Scan.SETTLE, was = 0.0, turntable.Scan.SETTLE
        try:
            app.connect(engine.DEMO)
            time.sleep(0.5)

            def wait():
                end = time.monotonic() + 60
                while app.busy and time.monotonic() < end:
                    time.sleep(0.02)
            app.start("servo", 10)
            wait()
            few = len(app.own_cloud())
            self.assertTrue(app.state()["canFill"])
            app.fill()
            wait()
            self.assertAlmostEqual(len(app.own_cloud()) / few, 2, delta=0.1)
            self.assertEqual([a for a, _ in app.scan.asked],
                             [*range(0, 180, 10), *range(5, 180, 10)])
            self.assertEqual(app.state()["scans"], 1)
            saved = cloud.load_recording(app.export("npz")[1])[0]
            self.assertEqual(saved[18][0], 5)
        finally:
            turntable.Scan.SETTLE = was
            app.close()


class RefineTest(unittest.TestCase):
    def test_finds_how_the_lidar_leans(self):
        # The demo room, seen by a lidar that leans 2 degrees and sits 3 cm off the axis.
        true, rng = np.array([91, 2.0, 0.03, 0.01, 0, 1.0, -0.5]), np.random.default_rng(2)
        angles, low, high = np.arange(500) * 0.72, np.array([-3, -2, -1.2]), np.array([3, 2, 1.4])
        slices = []
        for turn in np.arange(0, 180, 2.0):
            start, end = (refine.place(true, np.full(500, turn), angles, np.full(500, d))
                          for d in (0.0, 1.0))
            way = end - start
            far = np.maximum((low - start) / way, (high - start) / way).min(axis=1)
            slices.append((float(turn), list(zip(angles, far * 1000 + rng.normal(0, 4, 500)))))
        fix, shift, before, after = refine.solve(slices, [90, 0, 0, 0, 0, 0, 0], 14)
        self.assertLess(after, 0.4 * before)
        for found, real, near in zip(fix, true, (0.1, 0.2, 0.006, 0.006)):
            self.assertAlmostEqual(found, real, delta=near)
        p = refine.rebuild(slices, fix, shift)
        above = p[(p[:, 2] > 1) & (np.hypot(p[:, 0], p[:, 1]) < 1.8)]
        self.assertLess(above[:, 2].std(), 0.008)       # a flat ceiling


class SharperSpinTest(unittest.TestCase):
    def test_follows_a_hand_that_pushes_unevenly(self):
        real = lambda t: 9 * t + 9 * np.sin(np.radians(9 * t)) + 5 * np.sin(np.radians(18 * t) + 1)
        turns = SpinTest().spin(real, 850)
        times, degrees, roll, _ = spin.solve(turns)
        degrees, axis, side = spin.straighten(turns, times, degrees, roll)
        slices = spin.to_slices(turns, times, degrees)
        guess = np.array([np.mean(d) for d, _ in slices])
        fix = np.array([roll, 0, axis / 1000, side / 1000, 0, 0, 0])
        shift = refine.straighten(slices, fix, np.zeros(len(slices)))
        fix, shift = refine.follow(slices, fix, shift, 0.1)

        def wrong(a):
            off = a - real(np.arange(len(a)) * 0.1 + 0.05)
            return np.abs(off - np.median(off)).mean()
        self.assertGreater(wrong(guess), 1.5)
        self.assertLess(wrong(guess + shift), 0.6)


class LapsTest(unittest.TestCase):
    def test_finds_how_the_turntable_rocked_and_slid(self):
        real = lambda t: 16 * t + 8 * np.sin(np.radians(16 * t)) + 4 * np.sin(np.radians(23 * t))
        turns = SpinTest().spin(real, 560)
        rock = lambda t: 2.0 * np.sin(t / 3.1)               # degrees, within the scan plane
        slices = []
        for k, (start, _, points) in enumerate(turns):
            a = np.array(points, float)
            slices.append((16 * (start + a[:, 0] / 3600), a + [rock(start), 0]))
        times, degrees, roll, _ = spin.solve([(s, e, p) for (s, e, _), (_, p) in zip(turns, slices)])
        fix = np.array([roll, 0, 0, 0, 0, 0, 0])
        level, tilt, fix = laps.level(slices, fix)
        truth = -rock(np.arange(560) * 0.1)
        self.assertLess(np.abs(tilt - np.median(tilt - truth) - truth).mean(), 0.3)
        shift = refine.straighten(level, fix, np.zeros(560))
        now, fix, motion = laps.solve(slices, tilt, fix, shift)
        turned = np.array([np.mean(t) for t, _ in now]) + motion[:, 0]
        off = turned - real(np.arange(560) * 0.1 + 0.05)
        self.assertLess(np.abs(off - np.median(off)).mean(), 0.7)
        walls = room.build(refine.rebuild(now, fix, motion))["walls"]
        sizes = sorted(np.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in walls)[-4:]
        for size, real_size in zip(sizes, (4, 4, 6, 6)):
            self.assertAlmostEqual(size, real_size, delta=0.12)


class ShapeTest(unittest.TestCase):
    """A 4 by 4 m room with a box in it, seen from a lidar 1 m up in the middle."""

    def room(self, seed=1):
        turn, down = np.meshgrid(np.radians(np.arange(0.5, 720, 1.0)),
                                 np.radians(np.arange(3, 177, 1.0)), indexing="ij")
        way = np.stack((np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn),
                        np.cos(down)), axis=-1).reshape(-1, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.minimum(np.where(way > 0, [2, 2, 1.4], [-2, -2, -1]) / way, 99).min(axis=1)
            near, away = np.array([1.0, -0.5, -1.0]) / way, np.array([1.6, 0.5, -0.3]) / way
        enter = np.nanmax(np.minimum(near, away), axis=1)
        leave = np.nanmin(np.maximum(near, away), axis=1)
        far = np.where((enter < leave) & (enter > 0), enter, far)
        return way * (far + np.random.default_rng(seed).normal(0, 0.004, len(far)))[:, None]

    def test_furniture_comes_out_in_its_real_shape(self):
        points = self.room()
        made = room.build(points)
        self.assertEqual(len(made["walls"]), 4)
        spots, faces = shape.furniture([(points, (0, 0, 0))], made)
        self.assertGreater(len(faces), 1000)
        self.assertLess(faces.max(), len(spots))
        middle, half = np.array([1.3, 0, -0.65]), np.array([0.3, 0.5, 0.35])
        off = np.abs(spots - middle) - half
        gap = np.where((off > 0).any(axis=1), np.linalg.norm(np.maximum(off, 0), axis=1),
                       -off.max(axis=1))
        self.assertLess(np.percentile(gap, 95), 0.03)
        spots2, faces2 = shape.furniture([(points, (0, 0, 0))], made, 0.02, True)
        self.assertGreater(np.ptp(spots2[:, 0]), 3.9)       # with the walls
        front = spots[spots[:, 0] < 1.02]
        self.assertGreater(np.ptp(front[:, 1]), 0.9)

    def test_flat_things_come_out_smooth(self):
        points = self.room()
        spots, _ = shape.furniture([(points, (0, 0, 0))], room.build(points))
        front = spots[(np.abs(spots[:, 0] - 1) < 0.02) & (np.abs(spots[:, 1]) < 0.4)
                      & (np.abs(spots[:, 2] + 0.65) < 0.25)]
        self.assertGreater(len(front), 500)
        self.assertLess(np.std(front[:, 0]), 0.0025)        # the readings scatter by 4 mm

    def test_a_paper_chain_becomes_a_strand(self):
        rng, points = np.random.default_rng(2), self.room()
        t = rng.uniform(0, 1, 1500)
        chain = np.column_stack((-1.4 + 2 * t, np.full(1500, 0.6), 1.3 - 1.2 * t * (1 - t)))
        way = chain / np.linalg.norm(chain, axis=1)[:, None]
        points = np.concatenate((points, chain + rng.normal(0, 0.01, (1500, 3))
                                 + way * rng.normal(0, 0.03, (1500, 1))))
        spots, faces = shape.furniture([(points, (0, 0, 0))], room.build(points))
        spots = spots[(spots[:, 2] > 0.8) & (np.abs(spots[:, 1] - 0.6) < 0.2)]
        self.assertGreater(np.ptp(spots[:, 0]), 1.5)
        u = np.clip((spots[:, 0] + 1.4) / 2, 0, 1)
        off = np.hypot(spots[:, 1] - 0.6, spots[:, 2] - (1.3 - 1.2 * u * (1 - u)))
        self.assertLess(np.percentile(off, 95), 0.05)

    def test_something_that_moved_is_left_out(self):
        points = self.room()
        n = len(points)
        k = np.arange(n)
        visitor = (k > n * 0.1) & (k < n * 0.14)
        points[visitor] *= 0.4 / np.linalg.norm(points[visitor], axis=1)[:, None]
        kept = shape.steady(points)
        close = (np.linalg.norm(kept, axis=1) < 0.5).sum()
        self.assertLess(close, 0.05 * visitor.sum())
        self.assertGreater(len(kept), 0.98 * (n - visitor.sum()))


class HouseTest(unittest.TestCase):
    """One walk through the demo home, used as a map, a second floor and a place to be."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.turns = [(t, t + 0.1, home.turn(t, t + 0.1, rng=rng))
                     for t in np.arange(0, home.SECONDS, 0.1)]
        cls.file = cloud.recording_bytes(cls.turns, "walk")

    def test_floors_are_stacked_saved_and_removed(self):
        app = engine.Engine(remember=False)

        def wait():
            while app.state()["walk"]:
                time.sleep(0.05)
        try:
            with self.assertRaises(engine.UserError):
                app.open_file(self.file, "walk.npz", "above")
            app.open_file(self.file, "walk.npz")
            wait()
            app.open_file(self.file, "walk.npz", "above")
            wait()
            app.change_floor({"name": "Upstairs"})
            app.change_floor({"height": 3})
            self.assertEqual([f["name"] for f in app.state()["floors"]], ["Floor 1", "Upstairs"])
            pose = app.floors[1]["pose"]
            self.assertAlmostEqual(np.hypot(pose[1], pose[2]), 0, delta=0.25)
            self.assertEqual([f["z"] for f in app.house()], [0, 3])
            self.assertEqual(app.room()["things"], [])
            app.open_project(app.project())
            self.assertEqual([f["name"] for f in app.state()["floors"]], ["Floor 1", "Upstairs"])
            self.assertEqual(app.export("glb")[0], "house.glb")
            middle = app._in_house(app.flat["cells"], app.floors[0]["pose"]).mean(axis=0)
            app.change_floor({"turn": 90})
            np.testing.assert_allclose(
                app._in_house(app.flat["cells"], app.floors[0]["pose"]).mean(axis=0), middle, atol=0.01)
            app.change_floor({"remove": True})
            self.assertEqual(len(app.floors), 1)
        finally:
            app.close()

    def test_finds_itself_on_a_map(self):
        walker = walk.Walker()
        for start, end, points in self.turns:
            walker.add(points, end - start)
        walker.finish()
        rng = np.random.default_rng(6)
        # The right floor is the second one. The first is the same home, mirrored.
        surface = walker.surface()
        finder = locate.Finder([surface * [-1, 1, -1, 1], surface])
        for t in np.arange(10, 25, 0.1):
            finder.take(t, t + 0.1, home.turn(t, t + 0.1, rng=rng))
        self.assertEqual(finder.status, "found")
        floor, x, y, _ = finder.where()
        self.assertEqual(floor, 1)
        mark = int(round(25 / 0.1)) - 1                  # the same moment of the first walk
        self.assertLess(np.hypot(x - walker.path[mark][0], y - walker.path[mark][1]), 0.15)


class UpdateTest(unittest.TestCase):
    def test_only_takes_a_newer_and_untouched_release(self):
        self.assertTrue(updates.newer("v5.10", "5.9"))
        self.assertFalse(updates.newer("v5.0", "5.0"))
        self.assertFalse(updates.newer("nightly", "5.0"))
        data = b"MZ" + b"new" * 1000
        asset = {"name": "C1Viewer.exe", "size": len(data),
                 "browser_download_url": updates.FILES + "v9.0/C1Viewer.exe",
                 "digest": "sha256:" + hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as folder:
            u = updates.Updater("5.0", folder)
            for wrong in ({"digest": None}, {"browser_download_url": "https://example.com/x"}):
                u.consider({"tag_name": "v9.0", "assets": [{**asset, **wrong}]})
                self.assertIsNone(u.found)
            u.consider({"tag_name": "v9.0", "assets": [asset]})
            self.assertEqual(u.found[0], "9.0")
            with mock.patch("urllib.request.urlopen", lambda *a, **k: io.BytesIO(data)):
                with open(u.download(), "rb") as f:
                    self.assertEqual(f.read(), data)
            with mock.patch("urllib.request.urlopen", lambda *a, **k: io.BytesIO(data[:-1] + b"!")):
                with self.assertRaises(ValueError):
                    u.download()
            self.assertEqual(os.listdir(folder), [])


class CheckTest(unittest.TestCase):
    def test_learns_offset_then_scale(self):
        self.assertEqual(engine.fit_checks([[1000, 1020]]), (1.0, 20.0))
        scale, offset = engine.fit_checks([[1000, 1020], [4000, 4050]])
        self.assertAlmostEqual(scale, 1.01)
        self.assertAlmostEqual(offset, 10)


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

    def test_several_circles(self):
        _, _, _, circle = spin.solve(self.spin(lambda t: 36 * t, 300))
        self.assertAlmostEqual(circle, 10, delta=0.3)

    def test_table_blocking_the_lower_half(self):
        turns = [(s, e, [(a, 40 if 95 < (a + 40) % 360 < 265 else d) for a, d in p])
                 for s, e, p in self.spin(lambda t: 6.5 * t, 600)]
        times, degrees, roll, circle = spin.solve(turns)
        degrees, _, _ = spin.straighten(turns, times, degrees, roll)
        self.assertAlmostEqual(circle, 55.4, delta=1)
        self.assertAlmostEqual(roll, 40, delta=1)
        error = degrees - 6.5 * times
        self.assertLess(abs(error - sorted(error)[len(error) // 2]).max(), 5)

    def test_rejects_a_lidar_that_is_not_turning(self):
        with self.assertRaises(spin.SpinError):
            spin.solve(self.spin(lambda t: 30, 200))


if __name__ == "__main__":
    unittest.main()
