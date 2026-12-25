"""Works out how the lidar really sat on its stand, using the room itself as the ruler.

A lidar that leans a degree on its mount, or sits a little off the turning axis, bends
every flat surface by centimetres. Real ceilings are level and real walls are flat and
upright, so the mount, the range bias and the turning angles are adjusted together until
the surfaces that the scan found come out that way.
"""
import numpy as np

import cloud
import room

# roll and lean of the mount in degrees, the two offsets in metres, how far every range
# reads long in metres, and the two ways the turning axis can lean, in degrees.
NAMES = ("roll", "lean", "axis", "side", "long", "tip_x", "tip_y")
EXPECT = np.array([3.0, 3.0, 0.05, 0.05, 0.003, 3.0, 3.0])     # typical size of each. The C1 reads true to 3 mm.


def place(fix, turn, angle, far):
    """Points for readings, with x, y level and z up. turn: the stand's angle, degrees."""
    roll, lean, axis, side, long, tip_x, tip_y = fix
    a, t = np.radians(angle + roll), np.radians(turn)
    d = far - long
    across, up = d * np.sin(a) + side, d * np.cos(a)
    b = np.radians(lean)
    out, up = axis + up * np.sin(b), up * np.cos(b)      # the scan plane leans outward
    x = out * np.cos(t) - across * np.sin(t)
    y = out * np.sin(t) + across * np.cos(t)
    p, q = np.radians(tip_x), np.radians(tip_y)
    return np.column_stack((x + up * q, y - up * p, up - x * q + y * p))


def _readings(slices, least=0.25):
    rows = []
    for k, (turn, points) in enumerate(slices):
        a = np.asarray(points, float).reshape(-1, 2)
        t = np.broadcast_to(np.asarray(turn, float), len(a))
        ok = a[:, 1] > least * 1000
        rows.append(np.column_stack((np.full(ok.sum(), k), t[ok], a[ok, 0], a[ok, 1] / 1000)))
    return np.concatenate(rows)


def _surfaces(points):
    """The ceiling, the floor and the walls: [(kind, heading or 0, distance), ...]."""
    made = room.build(points)
    found = [("flat", 0.0, made["ceiling"]), ("flat", 0.0, made["floor"])]
    for x1, y1, x2, y2 in made["walls"]:
        size = np.hypot(x2 - x1, y2 - y1)
        if size > 0.8:
            h = np.arctan2(x2 - x1, -(y2 - y1))
            found.append(("wall", float(h), float(x1 * np.cos(h) + y1 * np.sin(h)),
                          (x1, y1, x2, y2)))
    return found, made


def _choose(points, surfaces, gate):
    """Which surface each reading lies on, or -1."""
    best, which = np.full(len(points), gate), np.full(len(points), -1)
    low, high = min(s[2] for s in surfaces[:2]), max(s[2] for s in surfaces[:2])
    for k, s in enumerate(surfaces):
        if s[0] == "flat":
            off = np.abs(points[:, 2] - s[2])
        else:
            off = np.abs(points[:, 0] * np.cos(s[1]) + points[:, 1] * np.sin(s[1]) - s[2])
            along = -points[:, 0] * np.sin(s[1]) + points[:, 1] * np.cos(s[1])
            x1, y1, x2, y2 = s[3]
            ends = sorted((-x * np.sin(s[1]) + y * np.cos(s[1])) for x, y in ((x1, y1), (x2, y2)))
            off = np.where((along > ends[0] + 0.05) & (along < ends[1] - 0.05)
                           & (points[:, 2] > low + 0.12) & (points[:, 2] < high - 0.12), off, 9)
        near = off < best
        best[near], which[near] = off[near], k
    return which


def solve(slices, fix, knots=0, stiff=0.6, rounds=(0.15, 0.10, 0.07, 0.05, 0.04, 0.04)):
    """Improve a mount. Returns (fix, how much to add to each slice's angle, before, after).

    fix: a first guess, in the order of NAMES. knots: how many places along the scan where
    the turning angle may be off, by about stiff degrees from one to the next.
    """
    data = _readings(slices)
    if len(data) > 60000:
        data = data[np.sort(np.random.default_rng(0).permutation(len(data))[:60000])]
    k, turn, angle, far = data.T
    fix, n = np.array(fix, float), len(slices)
    first = np.array(fix)
    spots = np.linspace(0, n - 1, knots) if knots else np.zeros(0)
    bend = np.zeros(knots)

    def points(fix, bend):
        return place(fix, turn + (np.interp(k, spots, bend) if knots else 0), angle, far)

    before = after = None
    for gate in rounds:
        p = points(fix, bend)
        surfaces, _ = _surfaces(p)
        for _ in range(4):
            p = points(fix, bend)
            which = _choose(p, surfaces, gate)
            on = which >= 0
            used = [s for s in range(len(surfaces)) if (which == s).sum() > 150]
            on &= np.isin(which, used)
            if len(used) < 3 or on.sum() < 2000:
                return None
            # Big and close surfaces have far more readings. Even that out.
            count = np.bincount(which[on], minlength=len(surfaces))
            weight = 1 / np.sqrt(np.maximum(count, 1))[which[on]]
            weight *= 1 / weight.mean()

            def off(p):
                r = np.zeros(on.sum())
                w = which[on]
                for s in used:
                    m = w == s
                    q = p[m]
                    r[m] = q[:, 2] - surfaces[s][2] if surfaces[s][0] == "flat" else \
                        q[:, 0] * np.cos(surfaces[s][1]) + q[:, 1] * np.sin(surfaces[s][1]) \
                        - surfaces[s][2]
                return r
            kk, tt, aa, ff = k[on], turn[on], angle[on], far[on]
            hats = np.stack([np.interp(kk, spots, np.eye(knots)[i]) for i in range(knots)], 1) \
                if knots else np.zeros((on.sum(), 0))
            now = tt + hats @ bend
            r = off(place(fix, now, aa, ff))
            columns = []
            for i in range(len(fix)):
                more = np.array(fix)
                e = 0.05 if i in (0, 1, 5, 6) else 0.001
                more[i] += e
                columns.append((off(place(more, now, aa, ff)) - r) / e)
            swing = (off(place(fix, now + 0.05, aa, ff)) - r) / 0.05
            here = p[on]
            for s in used:                          # the surfaces can move too
                m = which[on] == s
                columns.append(np.where(m, -1.0, 0.0))
                if surfaces[s][0] == "wall":
                    h = surfaces[s][1]
                    columns.append(np.where(m, -here[:, 0] * np.sin(h) + here[:, 1] * np.cos(h), 0))
            J = np.column_stack(columns + [hats * swing[:, None]])
            w = weight / (1 + (r / 0.012) ** 2) / 0.008 ** 2 / 12   # neighbors aren't independent
            H, g = (J.T * w) @ J, (J.T * w) @ r
            m = len(fix)
            H[np.arange(m), np.arange(m)] += 1 / EXPECT ** 2
            g[:m] += (fix - first) / EXPECT ** 2
            if knots:
                a = len(H) - knots
                D = np.diff(np.eye(knots), axis=0) / stiff
                H[a:, a:] += D.T @ D + np.ones((knots, knots)) * 100
                g[a:] += D.T @ (D @ bend) + 100 * bend.sum()
            step = np.linalg.solve(H + np.eye(len(H)) * 1e-6, -g)
            fix = fix + step[:m]
            if knots:
                bend = bend + step[-knots:]
            i = m
            for s in used:
                old = list(surfaces[s])
                old[2] += step[i]
                i += 1
                if old[0] == "wall":
                    old[1] += step[i]
                    i += 1
                surfaces[s] = tuple(old)
            size = float(np.sqrt(np.average(np.minimum(np.abs(r), 0.05) ** 2, weights=weight)))
            if before is None:
                before = size
            after = size
    shift = np.interp(np.arange(n), spots, bend) if knots else np.zeros(n)
    return fix, shift, before, after


def rebuild(slices, fix, shift, least=0.15):
    """Every reading of a scan as points."""
    out = [np.empty((0, 3))]
    for (turn, points), more in zip(slices, shift):
        a = np.asarray(points, float).reshape(-1, 2)
        ok = a[:, 1] >= least * 1000
        t = np.broadcast_to(np.asarray(turn, float), len(a))[ok] + more
        out.append(place(fix, t, a[ok, 0], a[ok, 1] / 1000))
    return np.concatenate(out)
