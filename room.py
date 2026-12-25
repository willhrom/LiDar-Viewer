"""Turns a 3D scan into a simple solid room: walls, floor and furniture blocks."""
import json
import struct

import numpy as np

CELL = 0.05
SPAN = 24.0      # metres covered by the grid, centered on the lidar
THICK = 0.10     # wall thickness
TALL = 0.40      # anything that ends lower than this below the ceiling is furniture
WALL, FLOOR, THINGS = (0.93, 0.91, 0.87), (0.62, 0.48, 0.35), (0.33, 0.47, 0.62)


class RoomError(Exception):
    pass


def _grid(cloud, ceiling):
    """Return (x, y, coverage, top) for each occupied floor cell below the ceiling."""
    side = int(SPAN / CELL)
    c = cloud[cloud[:, 2] < ceiling - 0.17]
    ij = np.floor((c[:, :2] + SPAN / 2) / CELL).astype(int)
    ok = ((ij >= 0) & (ij < side)).all(axis=1)
    key, z = ij[ok, 0] * side + ij[ok, 1], c[ok, 2]
    levels = np.zeros((side * side, 10), bool)
    levels[key, np.clip(((z - ceiling + 2.17) / 0.2).astype(int), 0, 9)] = True
    top = np.full(side * side, -np.inf)
    np.maximum.at(top, key, z)
    used = np.flatnonzero(levels.any(axis=1))
    return ((used // side + 0.5) * CELL - SPAN / 2, (used % side + 0.5) * CELL - SPAN / 2,
            levels[used].sum(axis=1), top[used])


def _runs(along, weak, is_open, gap=0.35, bridge=2.8):
    """Split positions on a line into [start, end] runs.

    A longer gap is bridged when enough weak cells show that the wall carries on,
    unless the lidar saw through it: then it's a doorway.
    """
    along, weak = np.sort(along), np.sort(weak)
    runs = []
    for part in np.split(along, np.flatnonzero(np.diff(along) > gap) + 1):
        start, end = part[0], part[-1]
        if runs and start - runs[-1][1] < bridge:
            low, high = runs[-1][1], start
            filled = np.unique(((weak[(weak > low) & (weak < high)] - low) / 0.15).astype(int))
            if len(filled) >= 0.6 * (high - low) / 0.15 and not is_open(low, high):
                runs[-1][1] = end
                continue
        runs.append([start, end])
    # Follow a thin line of weak cells past each end: often a wall far away.
    for run in runs:
        for side, way in ((0, -1), (1, 1)):
            ahead = np.sort((weak - run[side]) * way)
            ahead = np.concatenate(([0.0], ahead[ahead > 0]))
            stop = np.flatnonzero(np.diff(ahead) > 0.3)
            far = run[side] + way * ahead[stop[0] if len(stop) else -1]
            if abs(far - run[side]) > 0.3 and not is_open(*sorted((run[side], far))):
                run[side] = far
    return runs


def find_walls(scans, ceiling):
    """Return walls as [(x1, y1, x2, y2), ...]."""
    x, y, cover, top = _grid(np.concatenate([c for c, _ in scans]), ceiling)
    cells = [(*_grid(c, ceiling)[:2], *origin) for c, origin in scans]
    tall = top > ceiling - TALL
    strong = tall & (cover >= 3)
    if strong.sum() < 20:
        raise RoomError("Couldn't find any walls in this scan.")
    px, py, weight = x[strong], y[strong], np.minimum(cover[strong], 7).astype(float)
    wx, wy = x[tall], y[tall]
    angles = np.radians(np.arange(0, 180, 3))
    walls = []

    def seen_through(c, s, line):
        """Return a test: did the lidar see past this stretch of the line?"""
        crossings = [np.empty(0)]
        for cx, cy, ox, oy in cells:
            away = line - (-ox * s + oy * c)  # from this lidar to the line
            if abs(away) < 0.05:
                continue
            depth = -(cx - ox) * s + (cy - oy) * c
            beyond = depth * np.sign(away) > abs(away) + 0.35
            crossings.append(ox * c + oy * s + ((cx - ox) * c + (cy - oy) * s)[beyond]
                             * away / depth[beyond])
        crossing = np.concatenate(crossings)

        def test(low, high):
            edge = min(0.1, (high - low) / 4)
            return ((crossing > low + edge) & (crossing < high - edge)).sum() > 12 * (high - low)
        return test

    def repeats(q, line, start, end):
        """A slanted copy of a wall that is already there."""
        for q2, line2, start2, end2, _ in walls:
            if abs(np.sin(q - q2)) < 0.35:
                c, s = np.cos(q), np.sin(q)
                m = (start + end) / 2
                mx, my = m * c - line * s, m * s + line * c
                if abs(-mx * np.sin(q2) + my * np.cos(q2) - line2) < 0.35 and \
                        start2 - 0.2 < mx * np.cos(q2) + my * np.sin(q2) < end2 + 0.2:
                    return True
        return False

    for _ in range(40):
        best = None
        for q in angles:
            c, s = np.cos(q), np.sin(q)
            square = min(q % (np.pi / 2), np.pi / 2 - q % (np.pi / 2)) < 0.01
            across, along = -px * s + py * c, px * c + py * s
            bins = ((across + SPAN) / 0.04).astype(int)
            h = np.convolve(np.bincount(bins, weight, int(2 * SPAN / 0.04)), np.ones(3), "same")
            for b in np.argsort(-h)[:3]:
                line = (b + 0.5) * 0.04 - SPAN
                on = np.abs(across - line) < 0.08
                if on.sum() < 5:
                    continue
                close = np.abs(-wx * s + wy * c - line) < 0.10
                for start, end in _runs(along[on], (wx * c + wy * s)[close],
                                        seen_through(c, s, line)):
                    inside = on & (along >= start) & (along <= end)
                    score = weight[inside].sum() * (2.0 if square else 1.0)
                    if end - start >= (0.4 if square else 0.8) \
                            and (best is None or score > best[0]) \
                            and (square or not repeats(q, line, start, end)):
                        middle = np.average(across[inside], weights=weight[inside])
                        best = score, q, middle, start, end
        if best is None or best[0] < 30:
            break
        _, q, line, start, end = best
        walls.append([q, line, start, end, best[0]])
        across, along = -px * np.sin(q) + py * np.cos(q), px * np.cos(q) + py * np.sin(q)
        used = (np.abs(across - line) < 0.17) & (along > start - 0.12) & (along < end + 0.12)
        px, py, weight = px[~used], py[~used], weight[~used]
        if len(px) < 8:
            break
    return _join(_merge(walls))


def _merge(walls):
    """Combine doubled walls: parallel, close together and side by side."""
    done = []
    for q, line, start, end, score in sorted(walls, key=lambda w: -w[4]):
        for w in done:
            shared = min(end, w[3]) - max(start, w[2])
            if abs(w[0] - q) < 0.02 and abs(w[1] - line) < 0.28 \
                    and shared > 0.5 * min(end - start, w[3] - w[2]):
                w[1] = (w[1] * w[4] + line * score) / (w[4] + score)
                w[2], w[3], w[4] = min(start, w[2]), max(end, w[3]), w[4] + score
                break
        else:
            done.append([q, line, start, end, score])
    return done


def _join(walls, reach=0.45):
    """Stretch or trim wall ends so that they meet at corners."""
    fixed = [list(w[2:4]) for w in walls]
    for i, (q, line, start, end, _) in enumerate(walls):
        for side, here in ((0, start), (1, end)):
            best = None
            for j, (q2, line2, start2, end2, _) in enumerate(walls):
                cross = np.sin(q2 - q)
                if i == j or abs(cross) < 0.3:
                    continue
                at = (line * np.cos(q2 - q) - line2) / cross
                at2 = (line - line2 * np.cos(q2 - q)) / cross
                if abs(at - here) < reach and start2 - reach < at2 < end2 + reach \
                        and (best is None or abs(at - here) < abs(best - here)):
                    best = at
            if best is not None:
                fixed[i][side] = best
    out = []
    for (q, line, *_), (start, end) in zip(walls, fixed):
        if end - start > 0.15:
            c, s = np.cos(q), np.sin(q)
            out.append((start * c - line * s, start * s + line * c,
                        end * c - line * s, end * s + line * c))
    return out


def find_things(cloud, origin, walls, ceiling, floor, size=0.10):
    """Return the furniture one scan saw: [(x, y, height_of_top), ...]."""
    x, y, _, top = _grid(cloud, ceiling)
    keep = top < ceiling - TALL
    for x1, y1, x2, y2 in walls:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        keep &= np.hypot(x - x1 - t * dx, y - y1 - t * dy) > 0.14
    side = int(SPAN / size)
    height = np.full((side, side), -np.inf)
    np.maximum.at(height, (((x[keep] + SPAN / 2) / size).astype(int),
                           ((y[keep] + SPAN / 2) / size).astype(int)), top[keep])

    def around(a, combine, start):
        out = np.full_like(a, start)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                out = combine(out, np.roll(a, (i, j), (0, 1)))
        return out

    # Close small holes, then drop specks: cells with hardly any neighbors.
    full = np.isfinite(height)
    closed = around(around(full, np.logical_or, False), np.logical_and, True) | full
    neighbors = sum(np.roll(closed, (i, j), (0, 1)).astype(int)
                    for i in (-1, 0, 1) for j in (-1, 0, 1))
    closed &= neighbors >= 5
    label = np.where(closed, np.arange(1, closed.size + 1).reshape(closed.shape), 0)
    for _ in range(40):  # spread the highest label through each group of cells
        label = np.where(closed, around(label, np.maximum, 0), 0)
    closed &= np.bincount(label.ravel())[label] >= 8
    filled = np.where(full, height, around(height, np.maximum, -np.inf))

    def hidden(px, py):
        """Behind a wall as seen from the lidar: a ghost of the wall itself."""
        px, py = px - origin[0], py - origin[1]
        for x1, y1, x2, y2 in walls - np.tile(origin, 2):
            det = px * (y2 - y1) - py * (x2 - x1)
            if abs(det) > 1e-9:
                far = (x1 * (y2 - y1) - y1 * (x2 - x1)) / det
                part = (x1 * py - y1 * px) / det
                if 0 < far < 1 and 0 <= part <= 1:
                    return True
        return False

    return [((i + 0.5) * size - SPAN / 2, (j + 0.5) * size - SPAN / 2,
             round(float(filled[i, j]) / 0.05) * 0.05)
            for i, j in zip(*np.nonzero(closed & np.isfinite(filled)))
            if filled[i, j] > floor + 0.1
            and not hidden((i + 0.5) * size - SPAN / 2, (j + 0.5) * size - SPAN / 2)]


def floor_outline(cloud, origin, walls, ceiling):
    """How far the floor reaches from one lidar, as a list of corners."""
    cloud = cloud - [*origin, 0]
    walls = walls - np.tile(origin, 2)
    c = cloud[cloud[:, 2] < ceiling - 0.17]
    bearing = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360
    reach = np.hypot(c[:, 0], c[:, 1])
    corners = [np.degrees(np.arctan2(w[k + 1], w[k])) for w in walls for k in (0, 2)]
    bearings = np.unique(np.concatenate(
        [np.arange(0, 360, 2.0)] + [[a - 0.05, a + 0.05] for a in corners]) % 360)
    outline = []  # (bearing, reach, whether a wall ends it)
    for b in bearings:
        c, s = np.cos(np.radians(b)), np.sin(np.radians(b))
        hits = []
        for x1, y1, x2, y2 in walls:
            det = c * (y2 - y1) - s * (x2 - x1)
            if abs(det) > 1e-9:
                far = (x1 * (y2 - y1) - y1 * (x2 - x1)) / det
                part = (x1 * s - y1 * c) / det
                if far > 0.1 and -1e-6 <= part <= 1 + 1e-6:
                    hits.append(far)
        near = reach[np.abs((bearing - b + 180) % 360 - 180) < 1.5]
        seen = np.percentile(near, 90) if len(near) > 5 else 0.5
        # The farthest wall that the lidar really saw in this direction.
        real = [h for h in hits if h < seen + 0.35]
        if not real and hits and min(hits) < seen + 1.0:
            real = [min(hits)]
        far = max(real) if real else min(seen, min(hits, default=seen))
        outline.append((b, far, bool(real)))
    # Where no wall was seen, only trust the reach if there's no wall nearby either.
    sure = np.array([b for b, _, wall in outline if wall] or [0.0])
    return [(origin[0] + far * np.cos(np.radians(b)), origin[1] + far * np.sin(np.radians(b)))
            for b, far, wall in outline
            if wall or np.abs((sure - b + 180) % 360 - 180).min() > 12]


def build(scans):
    """Return the room as {"walls", "things", "outlines", "floor", "ceiling"}.

    scans: [(cloud, (x, y)), ...] with each lidar's position, or one plain cloud.
    """
    if isinstance(scans, np.ndarray):
        scans = [(scans, (0.0, 0.0))]
    scans = [(c, np.asarray(origin, float)) for c, origin in scans]
    cloud = np.concatenate([c for c, _ in scans])
    if len(cloud) < 5000:
        raise RoomError("There aren't enough points. Finish a scan first.")
    h, edges = np.histogram(cloud[:, 2], np.arange(0.3, 6, 0.02))
    ceiling = float(edges[np.argmax(h)]) + 0.01
    below = np.sort(cloud[cloud[:, 2] < 0, 2])
    floor = float(below[min(len(below) - 1, 10)]) if len(below) else ceiling - 2.4
    walls = find_walls(scans, ceiling)
    lines = np.array(walls)
    things = {}
    for c, origin in scans:
        for x, y, top in find_things(c, origin, lines, ceiling, floor):
            spot = round(x, 2), round(y, 2)
            things[spot] = max(top, things.get(spot, top))
    return {"walls": walls, "things": [(x, y, top) for (x, y), top in things.items()],
            "openings": find_openings(scans, walls, floor, ceiling), "flat": False,
            "outlines": [(tuple(o), floor_outline(c, o, lines, ceiling)) for c, o in scans],
            "floor": floor, "ceiling": ceiling}


def build_flat(scans, height=2.44, level=1.0):
    """Build a room from a walk map, which has no heights.

    The walls get a usual ceiling height. level is how high the lidar was carried.
    """
    low, high = -level, height - level
    layers = np.arange(high - 1.9, high - 0.2, 0.2)
    tall = [(np.column_stack((np.tile(c, (len(layers), 1)), np.repeat(layers, len(c)))),
             np.asarray(o, float)) for c, o in scans if len(c)]
    if sum(len(c) for c, _ in tall) < 5000:
        raise RoomError("There isn't enough of a map yet. Walk a little further.")
    walls = find_walls(tall, high)
    lines = np.array(walls)
    points = np.concatenate([c for c, _ in scans])
    cells, count = np.unique(np.floor(points / 0.1).astype(int), axis=0, return_counts=True)
    spots = (cells + 0.5) * 0.1
    keep = count >= 3
    for x1, y1, x2, y2 in lines:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((spots[:, 0] - x1) * dx + (spots[:, 1] - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        keep &= np.hypot(spots[:, 0] - x1 - t * dx, spots[:, 1] - y1 - t * dy) > 0.18
    return {"walls": walls, "things": [(float(x), float(y), 0.0) for x, y in spots[keep]],
            "openings": find_openings(tall, walls, low, high, windows=False), "flat": True,
            "outlines": [(tuple(o), floor_outline(c, o, lines, high)) for c, o in tall],
            "floor": low, "ceiling": high}


def find_openings(scans, walls, floor, ceiling, windows=True):
    """Find doorways and windows.

    Returns [{"kind", "line": (x1, y1, x2, y2), "low", "high", "wall"}, ...], where wall
    is the index of the wall a window is in, or None for a gap between walls.
    """
    found = []
    clouds = [(c[(c[:, 2] > floor + 0.25) & (c[:, 2] < ceiling - 0.2)], o) for c, o in scans]

    def crossing(p, q):
        """Heights and positions where beams passed between two points and went on."""
        p, q = np.asarray(p), np.asarray(q)
        size = np.hypot(*(q - p))
        along = (q - p) / size
        out = []
        for c, origin in clouds:
            away = (c[:, 0] - origin[0]) * -along[1] + (c[:, 1] - origin[1]) * along[0]
            line = (p[0] - origin[0]) * -along[1] + (p[1] - origin[1]) * along[0]
            if abs(line) < 0.05:
                continue
            ok = away * np.sign(line) > abs(line) + 0.25
            share = line / away[ok]
            x = origin[0] + (c[ok, 0] - origin[0]) * share
            y = origin[1] + (c[ok, 1] - origin[1]) * share
            at = (x - p[0]) * along[0] + (y - p[1]) * along[1]
            inside = (at > 0) & (at < size)
            out.append(np.column_stack((at[inside], c[ok, 2][inside] * share[inside])))
        return np.concatenate(out) if out else np.empty((0, 2))

    # Doorways: a gap in the line of a wall, up to the next wall, that beams went through.
    def touches(p, skip):
        """Whether a wall's end meets another wall, so that it can't be a door jamb."""
        for k, (x1, y1, x2, y2) in enumerate(walls):
            if k != skip:
                e = np.array([x2 - x1, y2 - y1])
                t = np.clip((p - (x1, y1)) @ e / (e @ e), 0, 1)
                if np.hypot(*(p - (x1, y1) - t * e)) < 0.18:
                    return True
        return False

    seen = set()
    for i, w in enumerate(walls):
        a, b = np.array(w[:2]), np.array(w[2:])
        for end, way in ((a, a - b), (b, b - a)):
            if touches(end, i):
                continue
            way = way / np.hypot(*way)
            best = None
            for j, v in enumerate(walls):
                if i == j:
                    continue
                c, d = np.array(v[:2]), np.array(v[2:])
                e = d - c
                det = way[0] * e[1] - way[1] * e[0]
                if abs(det) < 0.2 * np.hypot(*e):      # the same line, carrying on
                    for corner in (c, d):
                        gap = (corner - end) @ way
                        side = abs((corner - end) @ (-way[1], way[0]))
                        if gap > 0.5 and side < 0.2 and (best is None or gap < best[0]):
                            best = gap, corner
                else:                                  # a wall across the way
                    gap = ((c[0] - end[0]) * e[1] - (c[1] - end[1]) * e[0]) / det
                    part = ((c[0] - end[0]) * way[1] - (c[1] - end[1]) * way[0]) / det
                    if gap > 0.05 and -0.05 <= part <= 1.05 and (best is None or gap < best[0]):
                        best = gap, end + way * gap
            if best is None or not 0.55 <= best[0] <= 2.6:
                continue
            middle = tuple(np.round((end + best[1]) / 2 / 0.25).astype(int))
            if any(abs(m[0] - middle[0]) <= 1 and abs(m[1] - middle[1]) <= 1 for m in seen):
                continue
            beams = crossing(end, best[1])
            spread = len(np.unique((beams[:, 0] / 0.1).astype(int))) * 0.1
            if len(beams) > 25 and spread > 0.5 * best[0]:
                seen.add(middle)
                found.append({"kind": "door" if best[0] <= 1.25 else "opening",
                              "line": tuple(float(v) for v in (*end, *best[1])),
                              "low": floor, "high": min(floor + 2.05, ceiling - 0.05),
                              "wall": None})
    if not windows:
        return found

    # Windows: a patch of wall with wall above and below, but beams passing through it.
    cloud = np.concatenate([c for c, _ in scans])
    size = 0.1
    for index, w in enumerate(walls):
        a, b = np.array(w[:2]), np.array(w[2:])
        length = np.hypot(*(b - a))
        if length < 0.9:
            continue
        way = (b - a) / length
        rel = cloud[:, :2] - a
        at, side = rel @ way, rel @ (-way[1], way[0])
        on = (np.abs(side) < 0.12) & (at > 0) & (at < length)
        shape = int(np.ceil(length / size)), int(np.ceil((ceiling - floor) / size))
        hit, past = np.zeros(shape, int), np.zeros(shape, int)

        def count(grid, u, v):
            i, k = (u / size).astype(int), ((v - floor) / size).astype(int)
            ok = (i >= 0) & (i < shape[0]) & (k >= 0) & (k < shape[1])
            np.add.at(grid, (i[ok], k[ok]), 1)
        count(hit, at[on], cloud[on, 2])
        beams = crossing(a, b)
        count(past, beams[:, 0], beams[:, 1])
        clear = (past >= 2) & (past > 2 * hit)
        k0, k1 = int(0.4 / size), shape[1] - 2
        columns = [i for i in range(shape[0]) if clear[i, k0:k1].sum() >= 4]
        for run in np.split(np.array(columns, int),
                            np.flatnonzero(np.diff(columns) > 1) + 1 if columns else []):
            if len(run) < 4:
                continue
            patch = clear[run[0]:run[-1] + 1]
            rows = np.flatnonzero(patch.mean(axis=0) > 0.5)
            if len(rows) < 4 or patch[:, rows[0]:rows[-1] + 1].mean() < 0.6:
                continue
            around = hit[run[0]:run[-1] + 1]
            below, above = around[:, max(0, rows[0] - 4):rows[0]], around[:, rows[-1] + 1:]
            if (below > 0).mean() < 0.4 or not above.size or (above > 0).mean() < 0.3:
                continue
            p, q = a + way * run[0] * size, a + way * min(length, (run[-1] + 1) * size)
            found.append({"kind": "window", "line": tuple(float(v) for v in (*p, *q)),
                          "low": float(floor + rows[0] * size),
                          "high": float(floor + (rows[-1] + 1) * size), "wall": index})
    return found


def wall_boxes(room):
    """Upright pieces of wall, [(x1, y1, x2, y2, low, high), ...], with windows left open."""
    low, high = room["floor"], room["ceiling"]
    boxes = []
    for index, (x1, y1, x2, y2) in enumerate(room["walls"]):
        length = float(np.hypot(x2 - x1, y2 - y1))
        ux, uy = (x2 - x1) / length, (y2 - y1) / length

        def piece(s, e, bottom, top):
            if e - s > 0.01 and top - bottom > 0.01:
                boxes.append((x1 + ux * s, y1 + uy * s, x1 + ux * e, y1 + uy * e, bottom, top))
        at = -THICK / 2                              # fill the corners
        holes = sorted((((o["line"][0] - x1) * ux + (o["line"][1] - y1) * uy, o)
                        for o in room["openings"] if o["wall"] == index), key=lambda h: h[0])
        for start, o in holes:
            size = np.hypot(o["line"][2] - o["line"][0], o["line"][3] - o["line"][1])
            piece(at, start, low, high)
            piece(start, start + size, low, o["low"])
            piece(start, start + size, o["high"], high)
            at = start + size
        piece(at, length + THICK / 2, low, high)
    for o in room["openings"]:                       # the wall above a doorway
        if o["wall"] is None and o["kind"] == "door":
            boxes.append((*o["line"], o["high"], high))
    return [tuple(float(v) for v in b) for b in boxes]


def _box(corners, low, high):
    """Triangles for an upright box on four counterclockwise corners."""
    b = [(*c, low) for c in corners]
    t = [(*c, high) for c in corners]
    faces = [(t[0], t[1], t[2], t[3]), (b[3], b[2], b[1], b[0])]
    faces += [(b[i], b[(i + 1) % 4], t[(i + 1) % 4], t[i]) for i in range(4)]
    return [p for a, b, c, d in faces for p in (a, b, c, a, c, d)]


def meshes(room, column=0.05):
    """Return [(name, color, triangles)], with triangles an (n, 3) array, z up."""
    low = room["floor"]
    walls = []
    for x1, y1, x2, y2, bottom, top in wall_boxes(room):
        length = np.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / length * THICK / 2, (y2 - y1) / length * THICK / 2
        walls += _box([(x1 + uy, y1 - ux), (x2 + uy, y2 - ux),
                       (x2 - uy, y2 + ux), (x1 - uy, y1 + ux)], bottom, top)
    things = []
    for x, y, top in room["things"]:
        r = column
        things += _box([(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)],
                       low, top)
    ground = [p for middle, edge in room["outlines"]
              for a, b in zip(edge, edge[1:] + edge[:1])
              for p in ((*middle, low), (*a, low), (*b, low))]
    return [(name, color, np.array(t, np.float32)) for name, color, t in
            (("Floor", FLOOR, ground), ("Walls", WALL, walls), ("Furniture", THINGS, things))
            if t]


def floor_area(room, size=0.05):
    """Square metres of floor inside the outlines, counting overlaps once."""
    seen = np.zeros((int(SPAN * 2 / size),) * 2, bool)
    centers = (np.arange(len(seen)) + 0.5) * size - SPAN
    for _, edge in room["outlines"]:
        inside = np.zeros_like(seen)
        for (x1, y1), (x2, y2) in zip(edge, edge[1:] + edge[:1]):
            rows = (y1 > centers) != (y2 > centers)
            if rows.any():
                cross = x1 + (centers[rows] - y1) * (x2 - x1) / (y2 - y1)
                inside[rows] ^= centers[None, :] < cross[:, None]
        seen |= inside
    return float(seen.sum() * size * size)


def stl_bytes(room, bed=0.18):
    """The room as a .stl for 3D printing, scaled to fit the bed.

    Returns (scale, bytes), where scale 50 means 1:50. The file is in millimetres.
    """
    low = room["floor"]
    # Columns overlap a little here: faces that only touch confuse slicers.
    parts = [tri for name, _, tri in meshes(room, 0.052) if name != "Floor"]
    walls = np.array(room["walls"])
    xs, ys = walls[:, [0, 2]], walls[:, [1, 3]]
    size = max(np.ptp(xs), np.ptp(ys)) + THICK
    scale = next((s for s in (20, 25, 30, 40, 50, 75, 100, 150, 200, 300) if size / s <= bed), 500)
    under = low - 0.0016 * scale                     # a 1.6 mm base plate
    for middle, edge in room["outlines"]:
        base = []
        for a, b in zip(edge, edge[1:] + edge[:1]):
            base += [(*middle, low + 0.01), (*a, low + 0.01), (*b, low + 0.01),
                     (*middle, under), (*b, under), (*a, under),
                     (*a, under), (*b, under), (*b, low + 0.01),
                     (*a, under), (*b, low + 0.01), (*a, low + 0.01)]
        parts.append(np.array(base, np.float32))
    for x1, y1, x2, y2 in room["walls"]:             # so that no wall hangs in the air
        length = np.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / length * THICK / 2, (y2 - y1) / length * THICK / 2
        parts.append(np.array(_box(
            [(x1 - ux + uy, y1 - uy - ux), (x2 + ux + uy, y2 + uy - ux),
             (x2 + ux - uy, y2 + uy + ux), (x1 - ux - uy, y1 - uy + ux)], under, low + 0.02),
            np.float32))
    tri = np.concatenate(parts).reshape(-1, 3, 3) * (1000 / scale)
    tri = tri - tri.min(axis=(0, 1))
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    out = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    out["n"], out["v"] = normal, tri
    return scale, b"C1 Viewer room".ljust(80, b" ") + struct.pack("<I", len(tri)) + out.tobytes()


def glb_bytes(parts):
    """The room as a .glb file, which Blender and Windows 3D Viewer open. Units are metres."""
    blob, views, accessors, nodes, shapes, materials = b"", [], [], [], [], []
    for k, (name, color, tri) in enumerate(parts):
        p = tri[:, [0, 2, 1]] * np.array([1, 1, -1], np.float32)  # glTF has y up
        a, b, c = p[0::3], p[1::3], p[2::3]
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        for data, extra in ((p, {"min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist()}),
                            (np.repeat(normal, 3, axis=0), {})):
            raw = np.ascontiguousarray(data, "<f4").tobytes()
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
            accessors.append({"bufferView": len(views) - 1, "componentType": 5126,
                              "count": len(data), "type": "VEC3", **extra})
            blob += raw
        materials.append({"name": name, "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [*color, 1], "metallicFactor": 0, "roughnessFactor": 0.9}})
        shapes.append({"name": name, "primitives": [{
            "attributes": {"POSITION": 2 * k, "NORMAL": 2 * k + 1}, "material": k}]})
        nodes.append({"name": name, "mesh": k})
    text = json.dumps({
        "asset": {"version": "2.0", "generator": "C1 Viewer"}, "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": shapes,
        "materials": materials, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}]}).encode()
    text += b" " * (-len(text) % 4)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)),
        struct.pack("<I4s", len(text), b"JSON"), text,
        struct.pack("<I4s", len(blob), b"BIN\0"), blob))
