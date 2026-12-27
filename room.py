"""Turns a 3D scan into a simple solid room: walls, floor and furniture blocks."""
import json
import struct

import numpy as np

CELL = 0.05
SPAN = 64.0      # metres covered by the grid, centered on the lidar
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


def find_walls(scans, ceiling, strict=False, solid=None):
    """Return walls as [(x1, y1, x2, y2), ...].

    strict: the map has been squared up, so a wall that is only a little off square is
really square, and a diagonal one has to be long and solid to count.
    solid: the points to draw walls from, if not simply all of the scans.
    """
    every = np.concatenate([c for c, _ in scans]) if solid is None else solid
    x, y, cover, top = _grid(every, ceiling)
    cells = [(*_grid(c, ceiling)[:2], *origin) for c, origin in scans]
    tall = top > ceiling - TALL
    strong = tall & (cover >= 3)
    if strong.sum() < 20:
        raise RoomError("Couldn't find any walls in this scan.")
    strong_at = np.flatnonzero(strong)
    px, py, weight = x[strong], y[strong], np.minimum(cover[strong], 7).astype(float)
    wx, wy = x[tall], y[tall]
    angles = np.arange(0, 180, 3)
    if strict:
        off = np.minimum(angles % 90, 90 - angles % 90)
        angles = angles[(off == 0) | (off >= 18)]
    angles = np.radians(angles)
    main = 0.0
    if not strict:
        # Nearly all walls run along two directions. Find those exactly, and look elsewhere
        # only for a wall that is clearly there.
        main = _main_direction(every, ceiling)
        angles = np.concatenate(([0.0], np.radians(np.arange(9, 90, 3))))
        angles = np.sort(np.concatenate((angles, angles + np.pi / 2)) + main)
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

    def band(line, c, s):
        """How far from the line a wall's readings may be. Far walls come out a bit bent."""
        if strict:
            return 0.08
        away = min(abs(line + ox * s - oy * c) for _, _, ox, oy in cells)
        return 0.08 + 0.03 * min(max(away - 3, 0), 4)

    def see_past(c, s, line, start, end, cover):
        """Whether it only hangs from the ceiling, such as a fan: the lidar sees past it."""
        if cover.mean() >= 5:
            return False
        test = seen_through(c, s, line)
        parts = np.linspace(start, end, max(2, int((end - start) / 0.25)) + 1)
        return np.mean([test(a, b) for a, b in zip(parts[:-1], parts[1:])]) > 0.5

    def edge_on(line, c, s, start, end):
        """A lidar can't see a wall that points right at it, so that's something else."""
        for _, _, ox, oy in cells:
            away, along = abs(line + ox * s - oy * c), ox * c + oy * s
            if away > 0.2 and away > 0.2 * np.hypot(away, max(start - along, along - end, 0)):
                return False
        return True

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
            turn = (q - main) % (np.pi / 2)
            square = min(turn, np.pi / 2 - turn) < 0.01
            across, along = -px * s + py * c, px * c + py * s
            bins = ((across + SPAN) / 0.04).astype(int)
            h = np.convolve(np.bincount(bins, weight, int(2 * SPAN / 0.04)), np.ones(3), "same")
            for b in np.argsort(-h)[:3]:
                line = (b + 0.5) * 0.04 - SPAN
                on = np.abs(across - line) < band(line, c, s)
                if on.sum() < 5:
                    continue
                close = np.abs(-wx * s + wy * c - line) < band(line, c, s) + 0.02
                for start, end in _runs(along[on], (wx * c + wy * s)[close],
                                        seen_through(c, s, line)):
                    inside = on & (along >= start) & (along <= end)
                    score = weight[inside].sum() * (2.0 if square else 1.0)
                    if not strict and see_past(c, s, line, start, end, cover[strong_at[inside]]):
                        continue
                    if not square:
                        filled = len(np.unique((along[inside] / 0.1).astype(int)))
                        if not strict and np.std(across[inside]) > 0.03:
                            continue            # a slanted wall is thin. Clutter isn't.
                        if end - start < 1.1 or filled < 0.75 * (end - start) / 0.1:
                            continue
                        score *= 0.6
                    if not strict and edge_on(line, c, s, start, end):
                        continue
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
        used = (np.abs(across - line) < band(line, np.cos(q), np.sin(q)) + 0.09) & (along > start - 0.12) & (along < end + 0.12)
        px, py, weight, strong_at = px[~used], py[~used], weight[~used], strong_at[~used]
        if len(px) < 8:
            break
    walls = _merge(walls)
    if not strict:
        walls = _connected(_flush(walls, every, ceiling))
    return _join(walls)


def _main_direction(cloud, ceiling):
    """The way that most of the walls run, in radians, 0 to a quarter turn."""
    z = cloud[:, 2]
    spots = np.unique(np.floor(cloud[(z < ceiling - 0.15) & (z > ceiling - 1.4), :2] / 0.02), axis=0) * 0.02
    if len(spots) > 40000:
        spots = spots[np.random.default_rng(0).permutation(len(spots))[:40000]]

    def straight(a):
        c, s = np.cos(a), np.sin(a)
        return sum((np.bincount(((v + 100) / 0.03).astype(int)) ** 2.0).sum()
                   for v in (spots[:, 0] * c + spots[:, 1] * s, spots[:, 1] * c - spots[:, 0] * s))
    tries = np.radians(np.arange(0, 90, 0.5))
    best = tries[np.argmax([straight(a) for a in tries])]
    fine = best + np.radians(np.arange(-0.6, 0.61, 0.1))
    return float(fine[np.argmax([straight(a) for a in fine])] % (np.pi / 2))


def _flush(walls, cloud, ceiling):
    """Move each wall exactly onto its readings: where most of them lie, to the centimetre."""
    z = cloud[:, 2]
    p = cloud[(z < ceiling - 0.12) & (z > ceiling - 1.9), :2]
    for w in walls:
        q, line, start, end = w[:4]
        along, off = p[:, 0] * np.cos(q) + p[:, 1] * np.sin(q), p[:, 1] * np.cos(q) - p[:, 0] * np.sin(q) - line
        on = (along > start) & (along < end) & (np.abs(off) < 0.12)
        if on.sum() < 50:
            continue
        # Count places along the wall and not readings, or the nearest bit decides alone.
        spots = np.unique(np.column_stack((np.floor(along[on] / 0.05), np.floor((off[on] + 0.2) / 0.01))), axis=0)
        h = np.convolve(np.bincount(spots[:, 1].astype(int), minlength=42), [1, 2, 3, 2, 1], "same")
        near = np.abs(off[on] - ((h.argmax() + 0.5) * 0.01 - 0.2)) < 0.025
        if near.sum() > 20:
            w[1] = line + float(np.median(off[on][near]))
    return walls


def _connected(walls, reach=0.45):
    """Drop short bits that stand alone."""
    ends = [[(a * np.cos(q) - line * np.sin(q), a * np.sin(q) + line * np.cos(q)) for a in (start, end)]
            for q, line, start, end, _ in walls]
    keep = []
    for i, w in enumerate(walls):
        near = False
        for j, (q, line, start, end, _) in enumerate(walls):
            if i != j:
                for x, y in ends[i]:
                    along, off = x * np.cos(q) + y * np.sin(q), y * np.cos(q) - x * np.sin(q) - line
                    near |= abs(off) < reach and start - reach < along < end + reach
        if near or w[3] - w[2] > 0.9:
            keep.append(w)
    return keep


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


def floor_outline(cloud, origin, walls, ceiling, steady=False):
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
    if len(outline) > 30 and steady:
        # Looking out through a window or a door ajar makes a thin spike. Leave it out:
        # another spot along the walk will have seen that place properly, if it matters.
        far = np.array([f for _, f, _ in outline])
        ring = np.stack([np.roll(far, k) for k in range(-2, 3)])
        low = ring.min(axis=0)
        open_ = np.stack([np.roll(low, k) for k in range(-2, 3)]).max(axis=0)
        outline = [(b, min(f, o + 0.4), wall and f <= o + 0.4)
                   for (b, f, wall), o in zip(outline, open_)]
    # Where no wall was seen, only trust the reach if there's no wall nearby either.
    sure = np.array([b for b, _, wall in outline if wall] or [0.0])
    return [(origin[0] + far * np.cos(np.radians(b)), origin[1] + far * np.sin(np.radians(b)))
            for b, far, wall in outline
            if wall or np.abs((sure - b + 180) % 360 - 180).min() > 12]


def levels(cloud):
    """The heights of the floor and the ceiling."""
    if len(cloud) < 5000:
        raise RoomError("There aren't enough points. Finish a scan first.")
    h, edges = np.histogram(cloud[:, 2], np.arange(0.3, 6, 0.02))
    ceiling = float(edges[np.argmax(h)]) + 0.01
    below = np.sort(cloud[cloud[:, 2] < 0, 2])
    if not len(below):
        return ceiling - 2.4, ceiling
    floor = float(below[min(len(below) - 1, 10)])
    # The floor is the lowest level that many readings share. Stray ones lie below it.
    h, edges = np.histogram(below, np.arange(floor - 0.09, 0.03, 0.02))
    many = np.flatnonzero(h > 0.25 * h.max()) if len(h) > 9 else []
    if len(many) and many[0] > 2 and h[many[0]] > 200 and h[many[0]] > 6 * h[many[0] - 2]:
        floor = float(edges[many[0] + int(np.argmax(h[many[0]:many[0] + 5]))]) + 0.01
    return floor, ceiling


def build(scans):
    """Return the room as {"walls", "things", "outlines", "floor", "ceiling"}.

    scans: [(cloud, (x, y)), ...] with each lidar's position, or one plain cloud.
    """
    if isinstance(scans, np.ndarray):
        scans = [(scans, (0.0, 0.0))]
    scans = [(c, np.asarray(origin, float)) for c, origin in scans]
    floor, ceiling = levels(np.concatenate([c for c, _ in scans]))
    walls = find_walls(scans, ceiling)
    lines = np.array(walls)
    things = {}
    for c, origin in scans:
        for x, y, top in find_things(c, origin, lines, ceiling, floor):
            spot = round(x, 2), round(y, 2)
            things[spot] = max(top, things.get(spot, top))
    return {"walls": walls, "things": [(x, y, top) for (x, y), top in things.items()],
            "openings": find_windows(scans, walls, floor, ceiling), "flat": False,
            "outlines": [(tuple(o), floor_outline(c, o, lines, ceiling)) for c, o in scans],
            "floor": floor, "ceiling": ceiling}


def _spread(grid, steps, inside=None):
    """Grow a grid by whole cells, up, down and sideways, without leaving inside."""
    for _ in range(steps):
        grown = grid.copy()
        grown[1:] |= grid[:-1]
        grown[:-1] |= grid[1:]
        grown[:, 1:] |= grid[:, :-1]
        grown[:, :-1] |= grid[:, 1:]
        grid = grown if inside is None else grown & (inside | grid)
    return grid


def _flood(start, inside):
    """Everything in inside that can be reached from start."""
    grid, count = start & inside, 0
    while grid.sum() != count:
        count = grid.sum()
        grid = _spread(grid, 8, inside) & inside
    return grid


def broken_walls(cells, walls, path, reach=2.4):
    """Outside walls that are mostly window: short solid pieces in a row, with gaps.

    The lidar sees straight out between the pieces, so nothing looks like a wall by
    itself. A row counts only if nobody walked through it or anywhere beyond it. If
    another wall stands just behind it, there must be solid wall or a corner at both ends.
    """
    found = []
    for axis in (0, 1):                              # walls along y, then along x
        other = 1 - axis
        straight = [w for w in walls if abs(w[2 + axis] - w[axis]) < 0.05]
        lines = np.arange(cells[:, axis].min(), cells[:, axis].max() + 0.05, 0.05)
        options = []
        for at in lines:
            along = np.sort(cells[np.abs(cells[:, axis] - at) < 0.08, other])
            if len(along) < 12:
                continue
            for run in np.split(along, np.flatnonzero(np.diff(along) > reach) + 1):
                low, high = run[0], run[-1]
                own = [sorted((w[other], w[2 + other])) for w in straight
                       if abs(w[axis] - at) < 0.2]
                bare = np.array([v for v in run if not any(a - 0.2 < v < b + 0.2
                                                           for a, b in own)])
                if not own or len(bare) < 8:
                    continue
                pieces = np.split(bare, np.flatnonzero(np.diff(bare) > 0.3) + 1)
                pieces = [p for p in pieces if len(p) >= 3]
                if not pieces:
                    continue
                start, end = pieces[0][0], pieces[-1][-1]
                # Either a row of short pieces, or one good piece further along the wall.
                if not (len(pieces) >= 3 and end - start > 2.5) and max(
                        p[-1] - p[0] for p in pieces) < 0.5:
                    continue
                span = (path[:, other] > low - 0.3) & (path[:, other] < high + 0.3)
                side = path[span, axis] - at
                if span.sum() < 5 or not ((side > 0.3).all() or (side < -0.3).all()):
                    continue
                away = -np.sign(side[0])
                behind = [w for w in walls if
                          0.3 < away * ((w[axis] + w[2 + axis]) / 2 - at) < 6
                          and min(w[other], w[2 + other]) < end - 0.5
                          and max(w[other], w[2 + other]) > start + 0.5]
                # With solid wall at both ends, whatever is behind has to be outside.
                def solid(place, k):
                    return any(abs(o[k] - place) < reach and (o[k] - place) * (2 * k - 1) <= 0.3
                               for o in own) or any(
                        abs(w[2 + other] - w[other]) < 0.05 and abs(w[other] - place) < 1.0
                        and min(w[axis], w[2 + axis]) - 0.5 < at < max(w[axis], w[2 + axis]) + 0.5
                        for w in walls)
                between = solid(start, 1) and solid(end, 0)
                if behind and not (between and len(pieces) >= 3):
                    continue
                options.append((sum(len(p) for p in pieces), at, start, end, own, away, len(pieces)))
        options.sort(key=lambda o: -o[0])
        kept = []
        for _, at, start, end, own, away, score in options:
            if any(abs(at - k[0]) < 0.6 and start < k[2] and end > k[1] for k in kept):
                continue
            kept.append((at, start, end))
            # Carry on from the solid wall it is in line with, and up to a corner.
            for a, b in own:
                if 0 < start - b < reach:
                    start = b
                if 0 < a - end < reach:
                    end = a
            for w in walls:
                if abs(w[2 + other] - w[other]) < 0.05 and min(
                        abs(w[axis] - at), abs(w[2 + axis] - at)) < 0.4:
                    if abs(w[other] - end) < 1.0:
                        end = w[other]
                    if abs(w[other] - start) < 1.0:
                        start = w[other]
            near = min((w[axis] for w in straight if abs(w[axis] - at) < 0.2),
                       key=lambda v: abs(v - at))
            # Only the parts that the solid walls leave open.
            for a, b in sorted(own) + [(end, end)]:
                if min(a, end) - start > 0.1:
                    stop = min(a, end)
                    found.append(((near, start, near, stop) if axis == 0
                                  else (start, near, stop, near), axis, away, score))
                start = max(start, b)

    def goes_on(wall, axis, away, _):
        """Whether another wall crosses it and runs on: then it isn't the outside."""
        other = 1 - axis
        return any(abs(w[2 + other] - w[other]) < 0.05
                   and wall[other] + 0.5 < w[other] < wall[2 + other] - 0.5
                   and max(away * (w[axis] - wall[axis]), away * (w[2 + axis] - wall[axis])) > 1.0
                   and min(away * (w[axis] - wall[axis]), away * (w[2 + axis] - wall[axis])) < 0.3
                   for w in list(walls) + kept)
    kept = []
    for f in sorted(found, key=lambda f: -f[3]):     # most posts first
        if not goes_on(*f):
            kept.append(tuple(float(v) for v in f[0]))
    return kept


def walked_floor(open_floor, walls, path, least=3, size=0.1):
    """The floor of a walk: where beams passed, as far as the walls, without the leaks.

    open_floor: rows of (x, y, turns that saw it). Returns (grid, x and y of its corner).
    """
    low = np.floor(open_floor[:, :2].min(axis=0) / size - 5) * size
    shape = np.ceil((open_floor[:, :2].max(axis=0) - low) / size + 5).astype(int)
    free = np.zeros(shape, bool)
    ij = np.floor((open_floor[open_floor[:, 2] >= least, :2] - low) / size).astype(int)
    free[ij[:, 0], ij[:, 1]] = True
    x, y = np.meshgrid(*(low[k] + (np.arange(shape[k]) + 0.5) * size for k in (0, 1)),
                       indexing="ij")
    wall = np.zeros(shape, bool)
    for x1, y1, x2, y2 in walls:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        wall |= np.hypot(x - x1 - t * dx, y - y1 - t * dy) < 0.075
    steps = np.zeros(shape, bool)
    ij = np.clip(np.floor((path - low) / size).astype(int), 0, shape - 1)
    steps[ij[:, 0], ij[:, 1]] = True
    steps = _spread(steps, 3, ~wall)
    free = (free | steps) & ~wall
    # Light that only got out through a gap makes thin strips. Take those away.
    wide = ~_spread(~free, 4)
    free = (_spread(wide, 5, free) & free) | steps
    free = _flood(steps, free)
    # Furniture leaves small holes, and beams stop a little short of the walls.
    edge = np.zeros(shape, bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    left = ~free & ~wall
    left &= ~_flood(edge, left)
    while left.any():
        one = np.zeros(shape, bool)
        one[tuple(np.argwhere(left)[0])] = True
        one = _flood(one, left)
        if one.sum() * size * size < 1.5:
            free |= one
        left &= ~one
    return _spread(free, 4, ~wall) | (wall & _spread(free, 1)), low


def _tiles(grid, low, size=0.1):
    """A grid as a few rectangles: [(middle, four corners), ...]."""
    done, live = [], {}
    for i in range(grid.shape[0] + 1):
        row = grid[i] if i < grid.shape[0] else np.zeros(grid.shape[1], bool)
        ends = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(int), [0]))))
        runs = {(int(a), int(b)) for a, b in zip(ends[::2], ends[1::2])}
        for run in [r for r in live if r not in runs]:
            done.append((live.pop(run), i, *run))
        for run in runs:
            live.setdefault(run, i)
    out = []
    for i0, i1, j0, j1 in done:
        a, b, c, d = (float(v) for v in (low[0] + i0 * size, low[1] + j0 * size,
                                         low[0] + i1 * size, low[1] + j1 * size))
        out.append((((a + c) / 2, (b + d) / 2), [(a, b), (c, b), (c, d), (a, d)]))
    return out


def build_flat(scans, height=2.44, level=1.0, cells=None, open_floor=None, path=None):
    """Build a room from a walk map, which has no heights.

    The walls get a usual ceiling height. level is how high the lidar was carried.
    cells: the finished map as points, which is cleaner than the scans themselves.
    open_floor, path: where beams passed (x, y, times seen), and where the lidar went.
    """
    low, high = -level, height - level
    layers = np.arange(high - 1.9, high - 0.2, 0.2)
    tall = [(np.column_stack((np.tile(c, (len(layers), 1)), np.repeat(layers, len(c)))),
             np.asarray(o, float)) for c, o in scans if len(c)]
    if sum(len(c) for c, _ in tall) < 5000:
        raise RoomError("There isn't enough of a map yet. Walk a little further.")
    if cells is None:
        walls = find_walls(tall, high)
    else:
        # Every beam still counts for the floor, but only the map draws walls.
        solid = np.column_stack((np.tile(cells, (len(layers), 1)), np.repeat(layers, len(cells))))
        walls = find_walls(tall, high, strict=True, solid=solid)
    traced = cells is not None and open_floor is not None and len(open_floor) > 100
    if traced:
        walls = _corners(walls, path)
        extra = broken_walls(cells, walls, path)
        ground, corner = walked_floor(open_floor, walls + extra, path)
        extra = [w for w in (_trimmed(w, ground, corner) for w in extra) if w]
        walls = _in_line([w for w in walls if _beside(w, ground, corner).mean() > 0.3] + extra)
        walls = _corners(walls, path)
        ground, corner = walked_floor(open_floor, walls, path)
        if not walls:
            raise RoomError("Couldn't find any walls. Walk through the rooms again.")
    lines = np.array(walls)
    outlines = _tiles(ground, corner) if traced else [
        (tuple(o), floor_outline(c, o, lines, high, steady=cells is not None))
        for c, o in tall]
    if traced:
        walls = [w for k, w in enumerate(walls) if _attached(k, walls)]
    # A walk is for the floor plan, so furniture and other clutter is left out of it.
    return {"walls": walls, "things": [],
            "openings": [], "flat": True,
            "outlines": outlines, "floor": low, "ceiling": high}


def _corners(walls, path, reach=0.85):
    """Meet at the corner where the ends of two walls nearly touch.

    Both have to end there, and nobody may have walked by: it could be a doorway.
    """
    walls = [list(w) for w in walls]
    for i, w in enumerate(walls):
        for v in walls[i + 1:]:
            across = [0 if abs(u[2] - u[0]) > abs(u[3] - u[1]) else 1 for u in (w, v)]
            if across[0] == across[1] or any(min(abs(u[2] - u[0]), abs(u[3] - u[1])) > 0.05
                                             for u in (w, v)):
                continue
            flat, up = (w, v) if across[0] == 0 else (v, w)
            x, y = (up[0] + up[2]) / 2, (flat[1] + flat[3]) / 2
            e = min((0, 2), key=lambda k: abs(flat[k] - x))
            f = min((1, 3), key=lambda k: abs(up[k] - y))
            if abs(flat[e] - x) < reach and abs(up[f] - y) < reach \
                    and np.hypot(*(path - (x, y)).T).min() > 1.2:
                pick = min if (e == 0) == (flat[0] < flat[2]) else max
                flat[e] = x if abs(flat[e] - x) < 0.3 else pick(flat[e], x)
                pick = min if (f == 1) == (up[1] < up[3]) else max
                up[f] = y if abs(up[f] - y) < 0.3 else pick(up[f], y)
    return [tuple(float(v) for v in w) for w in walls]


def _in_line(walls):
    """Join pieces that carry on from one another in the same line."""
    done = []
    for w in walls:
        w = list(w)
        again = True
        while again:
            again = False
            for v in done:
                for k in (0, 1):
                    if abs(w[k] - w[k + 2]) < 0.05 and abs(v[k] - v[k + 2]) < 0.05 \
                            and abs(w[k] - v[k]) < 0.12:
                        a, b = sorted((w[1 - k], w[3 - k])), sorted((v[1 - k], v[3 - k]))
                        if a[0] < b[1] + 0.12 and b[0] < a[1] + 0.12:
                            line = v[k] if b[1] - b[0] > a[1] - a[0] else w[k]
                            w[k] = w[k + 2] = line
                            w[1 - k], w[3 - k] = min(a[0], b[0]), max(a[1], b[1])
                            again = True
                            break
                if again:
                    done.remove(v)
                    break
        done.append(w)
    return [tuple(w) for w in done]


def _beside(wall, ground, corner, size=0.1):
    """Which of 19 spots along a wall have floor next to them. None: it's far outside."""
    a, b = np.array(wall[:2]), np.array(wall[2:])
    way = (b - a) / np.hypot(*(b - a))
    spots = a + (b - a) * np.linspace(0.05, 0.95, 19)[:, None]
    touched = np.zeros(19, bool)
    for off in (-0.25, 0.25):
        ij = np.floor((spots + off * np.array([-way[1], way[0]]) - corner) / size).astype(int)
        ok = ((ij >= 0) & (ij < ground.shape)).all(axis=1)
        touched[ok] |= ground[ij[ok, 0], ij[ok, 1]]
    return touched


def _attached(k, walls, least=1.15):
    """False for a short piece that touches no other wall: that's furniture or clutter."""
    a, b = np.array(walls[k][:2]), np.array(walls[k][2:])
    if np.hypot(*(b - a)) > least:
        return True
    for j, w in enumerate(walls):
        if j != k:
            c, d = np.array(w[:2]), np.array(w[2:])
            for p, q, e in ((c, d, a), (c, d, b), (a, b, c), (a, b, d)):
                t = np.clip((e - p) @ (q - p) / max((q - p) @ (q - p), 1e-9), 0, 1)
                if np.hypot(*(e - p - t * (q - p))) < 0.2:
                    return True
    return False


def _trimmed(wall, ground, corner):
    """The part of a wall that has floor along it, or None."""
    on = np.flatnonzero(_beside(wall, ground, corner))
    if len(on) < 2:
        return None
    a, b = np.array(wall[:2]), np.array(wall[2:])
    f0 = 0 if on[0] == 0 else 0.05 * (on[0] + 1)
    f1 = 1 if on[-1] == 18 else 0.05 * (on[-1] + 1)
    return tuple(float(v) for v in (*(a + (b - a) * f0), *(a + (b - a) * f1)))


def find_windows(scans, walls, floor, ceiling):
    """Find windows.

    Returns [{"kind", "line": (x1, y1, x2, y2), "low", "high", "wall"}, ...], where wall
    is the index of the wall it is in. Doors aren't guessed at: a gap in the walls just stays
    open, because furniture and unseen corners leave gaps that look the same as doorways.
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
    edges = [np.array(edge) for _, edge in room["outlines"]]
    low = np.min([e.min(axis=0) for e in edges], axis=0) - size
    high = np.max([e.max(axis=0) for e in edges], axis=0) + size
    shape = np.ceil((high - low) / size).astype(int)
    seen = np.zeros(shape, bool)
    xs, ys = (low[k] + (np.arange(shape[k]) + 0.5) * size for k in (0, 1))
    for edge in edges:
        inside = np.zeros(shape, bool)
        for (x1, y1), (x2, y2) in zip(edge, np.roll(edge, -1, axis=0)):
            rows = (y1 > ys) != (y2 > ys)
            if rows.any():
                cross = x1 + (ys[rows] - y1) * (x2 - x1) / (y2 - y1)
                inside[:, rows] ^= xs[:, None] < cross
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
