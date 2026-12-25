"""Scans an object on a turntable, with the lidar standing still.

The lidar lies on its side with its arrow pointing at the object, so every turn is an
upright slice through the turntable's middle. A thin post stands near the turntable's
edge. It passes close to the lidar once per circle and behind the object half a circle
later, which gives the timing of the spin and the exact place of the axis.
"""
import json
import math
import struct

import numpy as np

BIN = 0.5            # degrees per direction when looking for what moves
ANGLES, LAYER = 120, 0.004   # the finished surface: 3 degree steps, 4 mm layers


class ThingError(Exception):
    pass


def _table(turns, reach):
    """One row per turn and one column per direction, in metres. NaN where empty."""
    n = int(360 / BIN)
    out = np.full((len(turns), n), np.nan)
    for k, (_, _, points) in enumerate(turns):
        a = np.asarray(points, float).reshape(-1, 2)
        a = a[(a[:, 1] > 50) & (a[:, 1] < reach * 1000)]
        out[k, (a[:, 0] / BIN).astype(int) % n] = a[:, 1] / 1000
    # Each turn only fills some directions. Borrow a close neighbor where it's missing.
    for shift in (1, -1):
        near = np.roll(out, shift, axis=1)
        out = np.where(np.isnan(out), near, out)
    return out


def _runs(mask, join=2):
    """[(first, last), ...] for stretches of True, joining small gaps."""
    at = np.flatnonzero(mask)
    if not len(at):
        return []
    cut = np.flatnonzero(np.diff(at) > join)
    return list(zip(at[np.concatenate(([0], cut + 1))], at[np.concatenate((cut, [len(at) - 1]))]))


def _level(turns, passes):
    """Find the tilt of the slices from the post, which stands upright."""
    tilts = []
    for first, last, near in passes:
        for k in range(first, last + 1):
            a = np.asarray(turns[k][2], float)
            q = (a[:, 0] + 180) % 360 - 180
            ahead = a[:, 1] / 1000 * np.cos(np.radians(q))
            ok = (np.abs(q) < 60) & (ahead > near - 0.02) & (ahead < near + 0.06)
            x, y = a[ok, 1] / 1000 * np.cos(np.radians(q[ok])), a[ok, 1] / 1000 * np.sin(
                np.radians(q[ok]))
            for _ in range(4):               # a line through the post, ignoring the rest
                if len(x) < 8:
                    break
                slope, base = np.polyfit(y, x, 1)
                off = np.abs(x - slope * y - base)
                keep = off < max(0.006, np.median(off) * 2)
                x, y = x[keep], y[keep]
            if len(x) >= 8 and np.ptp(y) > 0.08:
                tilts.append(math.atan(slope))
    return float(np.median(tilts)) if len(tilts) >= 2 else 0.0


def solve(turns):
    """turns: [(start, end, [(degrees, mm), ...]), ...]. Returns a dict with the object."""
    if len(turns) < 60:
        raise ThingError("That was too short. Let it go round at least twice.")
    times = np.array([(a + b) / 2 for a, b, _ in turns])
    n = int(360 / BIN)
    angle = (np.arange(n) + 0.5) * BIN
    angle = (angle + 180) % 360 - 180
    front = np.abs(angle) < 62
    seen = _table(turns, 2.0)[:, front]
    view = np.radians(angle[front])

    # The nearest thing in front, looking along the arrow. The post is the closest
    # thing that ever comes by, and it is tall: it fills many directions at once.
    ahead = seen * np.cos(view)
    used = (~np.isnan(ahead)).sum(axis=0) > 0.2 * len(turns)
    ahead[:, ~used] = 9.0
    moves = np.nanpercentile(ahead, 95, axis=0) - np.nanpercentile(ahead, 5, axis=0) > 0.015
    if moves.sum() < 8:
        raise ThingError("Nothing seemed to turn in front of the arrow. Point the arrow on "
                         "the lidar at the object and try again.")
    live = np.where(moves, ahead, np.nan)
    rank = np.sort(np.where(np.isnan(live), np.inf, live), axis=1)
    fifth = rank[:, min(7, rank.shape[1] - 1)]
    closest = np.percentile(fifth[np.isfinite(fifth)], 0.5)
    close = fifth < closest + 0.022
    passes = [(int(a), int(b), float(closest)) for a, b in _runs(close, 3)]
    if len(passes) < 2:
        raise ThingError("The post has to pass the lidar at least twice. Stand it near the edge "
                         "of the turntable and let it go round two or three times.")
    middles = np.array([times[a:b + 1].mean() for a, b, _ in passes])
    gaps = np.diff(middles)
    if gaps.min() < 0.55 * np.median(gaps) or gaps.max() > 1.8 * np.median(gaps):
        raise ThingError("The post couldn't be followed all the way. Make sure nothing else on "
                         "the turntable sticks out as far as the post, and spin it steadily.")
    circle = float(np.median(gaps))
    if circle < 6:
        raise ThingError("That was too fast. Take about 20 to 30 seconds per circle.")
    tilt = _level(turns, passes)

    # Straighten every reading: x runs away from the lidar, y is along the post.
    rows = []
    for k, (start, end, points) in enumerate(turns):
        a = np.asarray(points, float).reshape(-1, 2)
        a = a[(a[:, 1] > 50) & (a[:, 1] < 3000)]
        q = np.radians((a[:, 0] + 180) % 360 - 180) + tilt
        d = a[:, 1] / 1000
        rows.append(np.column_stack((np.full(len(a), k), start + a[:, 0] / 360 * (end - start),
                                     d * np.cos(q), d * np.sin(q))))
    data = np.concatenate(rows)
    # Down is the side where something solid is nearer: the table the lidar lies on.
    side = np.degrees(np.arctan2(data[:, 3], data[:, 2]))
    sizes = [np.median(np.hypot(*data[np.abs(side - s) < 12][:, 2:].T))
             if (np.abs(side - s) < 12).sum() > 20 else 0.0 for s in (90, -90)]
    flip = sizes[0] < sizes[1]           # nothing at all there means closer than 5 cm
    if flip:
        data[:, 3] *= -1
    x, z, when, turn = data[:, 2], data[:, 3], data[:, 1], data[:, 0].astype(int)

    # Near passes: the post's front face, and how wide it is.
    near, wide = [], []
    for a, b, _ in passes:
        on = (turn >= a) & (turn <= b) & (x < closest + 0.03) & (x > closest - 0.02)
        near.append(np.median(x[on]))
        wide.append((times[b] - times[a] + 0.1) / circle * 2 * math.pi)
    x0, dwell = float(np.median(near)), float(np.median(wide))
    passing = np.zeros(len(x), bool)
    for a, b, _ in passes:
        passing |= (turn >= a) & (turn <= b)
    post = np.sort(z[passing & (np.abs(x - x0) < 0.012) & (np.abs(z) < 0.8)])
    parts = np.split(post, np.flatnonzero(np.diff(post) > 0.03) + 1)
    low, high = np.percentile(max(parts, key=len), (1, 99))    # the post, not the ceiling

    # Far passes: half a circle later, above or beside the object, against the background.
    phase = np.interp(when, middles, np.arange(len(middles)), left=np.nan, right=np.nan) % 1
    band = np.round((z / np.maximum(x, 0.05)) / 0.01).astype(int)
    ok = (x > x0 + 0.04) & (x < x0 + 0.9) & (z > low - 0.02) & (z < high + 0.12)
    quiet = ok & ((phase < 0.35) | (phase > 0.65))
    active = ok & (np.abs(phase - 0.5) < 0.16)
    order = np.argsort(band[quiet])
    keys, starts = np.unique(band[quiet][order], return_index=True)
    known = {k: v for k, v in zip(keys, np.split(x[quiet][order], starts[1:]))}
    fresh = np.zeros(len(x), bool)
    for k in np.unique(band[active]):
        usual = np.concatenate([known.get(k + s, np.empty(0)) for s in (-1, 0, 1)])
        mine = np.flatnonzero(active & (band == k))
        if not len(usual):
            fresh[mine] = True           # only the post ever gave a reading here
            continue
        usual = np.sort(usual)
        at = np.clip(np.searchsorted(usual, x[mine]), 1, len(usual) - 1) if len(usual) > 1 \
            else np.zeros(len(mine), int)
        gap = np.minimum(np.abs(usual[at] - x[mine]), np.abs(usual[at - 1] - x[mine]))
        fresh[mine] = gap > 0.012
    spots = x[fresh]
    if len(spots) < 12:
        raise ThingError("The post wasn't seen behind the object. Use one that is taller than "
                         "the object, such as a paper towel tube on end.")
    counts = np.histogram(spots, np.arange(x0 + 0.04, x0 + 0.92, 0.005))[0]
    counts = np.convolve(counts, np.ones(3), "same")
    # The post is as tall behind as in front, so its peak is the strongest one.
    peak = x0 + 0.04 + 0.005 * (int(np.argmax(counts)) + 0.5)
    x1 = float(np.median(spots[np.abs(spots - peak) < 0.01]))
    orbit = (x1 - x0) / 2
    thick = min(0.04, max(0.0, dwell * orbit / 2 - 0.004))
    axis = (x0 + x1) / 2 + thick
    if not 0.05 < orbit < 0.45:
        raise ThingError("The post couldn't be followed behind the object. Try a wider or taller "
                         "one, and keep the background clear.")

    inside = (when >= middles[0]) & (when <= middles[-1])
    theta = np.interp(when, middles, np.arange(len(middles)) * 360.0) % 360
    r = axis - x
    keep = inside & (np.abs(r) < orbit - 2 * thick - 0.006) & (z > low - 0.01) & (z < high + 0.05)
    r, z, theta = r[keep], z[keep], theta[keep]
    if len(r) < 500:
        raise ThingError("There wasn't enough of an object to see. Put it in the middle of the "
                         "turntable, inside the path of the post.")
    # The turntable's own surface: the lowest thick layer that reaches out to the post.
    outer = np.abs(r) > 0.6 * (orbit - 2 * thick)
    layers, edges = np.histogram(z[outer & (z < low + 0.06)], np.arange(low - 0.02, low + 0.062,
                                                                        0.004))
    base = float(edges[int(np.argmax(layers))] + 0.002) if layers.sum() > 100 else float(low)
    up = z > base + 0.007
    r, z, theta = r[up], z[up] - base, np.radians(theta[up])
    points = np.column_stack((r * np.cos(theta), -r * np.sin(theta), z))
    points = _tidy(points)
    if len(points) < 500:
        raise ThingError("There wasn't enough of an object to see. It may be too small or too "
                         "shiny.")
    surface = _surface(points)
    return {"points": points, "surface": surface, "circle": circle, "circles": len(middles) - 1,
            "axis": axis, "orbit": orbit, "tilt": math.degrees(tilt),
            "size": measure(points, surface)}


def _tidy(points, size=0.012, least=4):
    """Drop stray readings, which happen where the beam clips an edge."""
    cells = np.floor(points / size).astype(np.int64) + 512
    key = (cells[:, 0] << 20) | (cells[:, 1] << 10) | cells[:, 2]
    names, count = np.unique(key, return_counts=True)
    total = np.zeros(len(points), int)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                other = key + (a << 20) + (b << 10) + c
                at = np.clip(np.searchsorted(names, other), 0, len(names) - 1)
                total += np.where(names[at] == other, count[at], 0)
    return points[total >= least * 3]


def _surface(points):
    """Wrap a closed skin around the points: a radius for every direction and height."""
    top = float(np.percentile(points[:, 2], 99.7))
    rows = max(3, int(round(top / LAYER)))
    r = np.hypot(points[:, 0], points[:, 1])
    i = (np.degrees(np.arctan2(points[:, 1], points[:, 0])) % 360 / 360 * ANGLES).astype(int) \
        % ANGLES
    k = (points[:, 2] / top * rows).astype(int)
    ok = k < rows
    key = k[ok] * ANGLES + i[ok]
    order = np.lexsort((r[ok], key))
    names, start, count = np.unique(key[order], return_index=True, return_counts=True)
    grid = np.full(rows * ANGLES, np.nan)
    grid[names] = r[ok][order][start + (count * 0.75).astype(int)]
    grid = grid.reshape(rows, ANGLES)
    for _ in range(ANGLES + rows):       # fill gaps from their neighbors
        gap = np.isnan(grid)
        if not gap.any():
            break
        up = np.vstack((grid[1:], np.full((1, ANGLES), np.nan)))
        down = np.vstack((np.full((1, ANGLES), np.nan), grid[:-1]))
        stack = np.stack((np.roll(grid, 1, 1), np.roll(grid, -1, 1), up, down))
        have = ~np.isnan(stack)
        mean = np.where(have, stack, 0).sum(axis=0) / np.maximum(have.sum(axis=0), 1)
        grid = np.where(gap & have.any(axis=0), mean, grid)
    # A median keeps corners sharp while it removes the noise.
    padded = np.pad(np.pad(grid, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)), mode="edge")
    around = np.stack([padded[1 + a:1 + a + rows, 1 + b:1 + b + ANGLES]
                       for a in (-1, 0, 1) for b in (-1, 0, 1)])
    return {"grid": np.maximum(np.median(around, axis=0), 0.002), "top": top}


def mesh(surface):
    """Triangles of the closed surface: an (n, 3, 3) array in metres, z up."""
    grid, top = surface["grid"], surface["top"]
    grid = np.vstack((grid[:1], grid, grid[-1:]))
    rows = len(grid)
    heights = np.concatenate(([0], (np.arange(rows - 2) + 0.5) * top / (rows - 2), [top]))
    t = (np.arange(ANGLES) + 0.5) * 2 * math.pi / ANGLES
    p = np.stack((grid * np.cos(t), grid * np.sin(t), np.repeat(heights[:, None], ANGLES, 1)), 2)
    q = np.roll(p, -1, axis=1)
    side = np.concatenate((np.stack((p[:-1], q[:-1], q[1:]), 2).reshape(-1, 3, 3),
                           np.stack((p[:-1], q[1:], p[1:]), 2).reshape(-1, 3, 3)))
    ends = []
    for ring, turned, z in ((0, True, 0.0), (rows - 1, False, top)):
        middle = np.tile([0.0, 0.0, z], (ANGLES, 1))
        a, b = p[ring], q[ring]
        ends.append(np.stack((middle, b, a) if turned else (middle, a, b), 1))
    return np.concatenate((side, *ends)).astype(np.float32)


def measure(points, surface):
    """Width, depth, height and volume, with the object turned to its tightest box."""
    flat = points[:, :2]
    best = None
    for q in np.radians(np.arange(0, 90, 1.0)):
        c, s = math.cos(q), math.sin(q)
        u, v = flat[:, 0] * c + flat[:, 1] * s, -flat[:, 0] * s + flat[:, 1] * c
        w, d = (np.subtract(*np.percentile(a, (99.5, 0.5))) for a in (u, v))
        if best is None or w * d < best[0] * best[1]:
            best = float(w), float(d)
    tri = mesh(surface).astype(float)
    volume = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6
    return {"width": max(best), "depth": min(best), "height": surface["top"],
            "volume": float(volume)}


def stl_bytes(surface):
    """The object at its real size, in millimetres, for 3D printing."""
    tri = mesh(surface) * 1000
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    out = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    out["n"], out["v"] = normal, tri
    return b"C1 Viewer object".ljust(80, b" ") + struct.pack("<I", len(tri)) + out.tobytes()


def window_bytes(made):
    """For the window: JSON size, JSON, then the points and the triangles as floats."""
    tri = mesh(made["surface"])
    text = json.dumps({"points": len(made["points"]), "triangles": len(tri), **made["size"],
                       "circles": made["circles"]}).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + made["points"].astype("<f4").tobytes() \
        + tri.astype("<f4").tobytes()


# A made-up turntable, for the demo and the tests ------------------------------------
def pretend(start, end, spin, shape="vase", distance=0.45, height=0.16, orbit=0.17, beside=0.0,
            roll=0.0, noise=0.0025, rng=np.random):
    """One lidar turn, looking at a turntable that spin(time) has turned, in degrees."""
    a = np.arange(500) * 0.72
    when = start + a / 360 * (end - start)
    q = np.radians((a + roll + 180) % 360 - 180)
    turned = np.radians(spin(when))
    best = np.full(500, 9.0)
    dx, dz = np.cos(q), np.sin(q)
    with np.errstate(divide="ignore", invalid="ignore"):
        for level, first, last in ((-height, -9, 9), (1.9, -9, 9),
                                   (-height + 0.02, distance - 0.2, distance + 0.2)):
            d = level / dz                   # table, ceiling, turntable
            x = d * dx
            best = np.where((d > 0) & (x > first) & (x < last), np.minimum(best, d), best)
        d = 1.7 / dx                         # the wall behind, and one in front
        best = np.where(d > 0, np.minimum(best, d), best)
        d = -1.4 / dx
        best = np.where(d > 0, np.minimum(best, d), best)
    steps = np.arange(distance - 0.2, distance + 0.2, 0.001)
    x = steps[None, :] / np.maximum(dx, 1e-6)[:, None] * dx[:, None]
    z = steps[None, :] * np.tan(np.where(np.abs(q) < 1.4, q, 1.4))[:, None] + height - 0.02
    c, s = np.cos(turned)[:, None], np.sin(turned)[:, None]
    u = (distance - x) * c + beside * s      # into the turntable's own frame
    v = -(distance - x) * s + beside * c
    post = (np.hypot(u - orbit, v) < 0.02) & (z > 0) & (z < 0.36)
    if shape == "vase":
        body = np.hypot(u, v) < 0.055 + 0.025 * np.sin(z * 24 + 0.5)
        body &= (z > 0) & (z < 0.22)
    else:                                    # a box, a little off center
        body = (np.abs(u - 0.01) < 0.09) & (np.abs(v + 0.005) < 0.05) & (z > 0) & (z < 0.14)
    hit = post | body
    first = hit.argmax(axis=1)
    reached = hit.any(axis=1) & (dx > 0.17)
    d = steps[first] / np.maximum(dx, 1e-6)
    best = np.where(reached, np.minimum(best, d), best) + rng.normal(0, noise, 500)
    keep = (best > 0.05) & (best < 8)
    return list(zip(a[keep].tolist(), (best[keep] * 1000).tolist()))
