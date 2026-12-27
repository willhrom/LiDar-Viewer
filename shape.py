"""Builds the real shapes of a room's furniture from a 3D scan.

Each reading says two things: there is a surface where it ended, and nothing on the way
there. Both go into a fine grid of the room, averaged over every reading and every scan,
and the surface is taken from between the empty and the solid side. Whatever no beam
reached stays open: nothing is made up.
"""
import numpy as np

import progress
import strands

ACROSS, DOWN = 600, 300             # the view from the lidar: 0.6 degrees per cell
FINE = 0.015                        # a grid at least this fine also shows thin strands
BLOCK = 8                           # the grid is worked out in blocks of this many cells
MOST = 200_000_000                  # grid cells: about 2 GB of memory while it works


def steady(points):
    """Leave out what moved: things that were in the way once, but not on another pass.

    points: one scan from its own lidar, in the order it was measured. Someone walking by gets seen straight through at another time.
    """
    n, blocks = len(points), 12
    if n < 5000:
        return points
    r = np.linalg.norm(points, axis=1)
    across, down = 240, 120
    a = ((np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi)) % 1 * across).astype(int) % across
    d = np.minimum((np.arccos(np.clip(points[:, 2] / np.maximum(r, 1e-6), -1, 1)) / np.pi * down)
                   .astype(int), down - 1)
    cell, block = a * down + d, np.arange(n) * blocks // n
    key = cell * blocks + block
    order = np.lexsort((r, key))
    keys, first, count = np.unique(key[order], return_index=True, return_counts=True)
    low, high = np.full(across * down * blocks, np.nan), np.full(across * down * blocks, np.nan)
    low[keys] = r[order][first]
    high[keys] = r[order][first + count - 1]
    low, high = low.reshape(-1, blocks)[cell], high.reshape(-1, blocks)[cell]
    other = np.abs(np.arange(blocks) - block[:, None]) >= 2
    past = (low > (1.06 * r + 0.10)[:, None]) & other           # all of that pass went further
    same = (low < (1.05 * r + 0.06)[:, None]) & (high > (0.95 * r - 0.06)[:, None]) & other
    past, same = past.sum(axis=1), same.sum(axis=1)
    # Beams easily slip past a paper chain or a cable, so what hangs is kept if it was seen again.
    z = points[:, 2]
    h, edges = np.histogram(z[z > 0.3], np.arange(0.3, 6, 0.02))
    top = edges[h.argmax()] if h.sum() else 99
    hangs = (z > top - strands.DROP) & (same > 0)
    return points[(past <= same) | hangs]


def _view(points):
    """How far the lidar sees in every direction: a (ACROSS, DOWN) table, NaN if unknown."""
    r = np.linalg.norm(points, axis=1)
    ok = r > 0.15
    points, r = points[ok], r[ok]
    a = (np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi)) % 1 * ACROSS
    d = np.arccos(np.clip(points[:, 2] / r, -1, 1)) / np.pi * DOWN
    i, j = a.astype(int) % ACROSS, np.minimum(d.astype(int), DOWN - 1)
    a, d = a - np.floor(a) - 0.5, d - j - 0.5          # where in its cell each reading is
    key = i * DOWN + j
    view = _averaged(key, r)
    for _ in range(TILTS):
        # On a slanted surface the readings of one cell differ, and few are at its middle.
        # Move each along the slant to the middle before averaging.
        across, down = _slopes(np.log(view))
        across, down = (np.nan_to_num(np.clip(s, -0.3, 0.3)).ravel()[key] for s in (across, down))
        view = _averaged(key, r * np.exp(-a * across - d * down))
    if FITS:
        view = _fitted(points, view, np.isfinite(view))
    return view


PATCH, FITS = 3, 3         # how many cells a flat patch reaches, and how often it's fitted
SPREAD, ROUGH = 1.3, 1.0   # how fast its hold fades, and how uneven a surface may be to get one


def _fitted(points, view, fill):
    """The view again, from small flat patches laid through all readings around each cell.

    On a flat surface one over the distance is exactly a dot product of the direction and one
    vector. So for every cell that vector is fitted to the readings of the cells around it,
    leaving out those on the other side of an edge. view: a first guess. fill: cells to do.
    """
    r = np.linalg.norm(points, axis=1)
    ok = r > 0.15
    d, r = points[ok] / r[ok, None], r[ok]
    i = (np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1 * ACROSS).astype(int) % ACROSS
    j = np.minimum((np.arccos(np.clip(d[:, 2], -1, 1)) / np.pi * DOWN).astype(int), DOWN - 1)
    key = i * DOWN + j
    # Readings of one cell that lie apart belong to different things: keep the usual one.
    guess = view.ravel()[key]
    near = np.abs(r / guess - 1) < 0.03 + 0.02 / guess
    key, d, r = key[near], d[near], r[near]
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    n = ACROSS * DOWN
    many = np.bincount(key, minlength=n).astype(np.float32)
    sums = [np.bincount(key, d[:, a] * d[:, b], n) for a, b in pairs] \
        + [np.bincount(key, d[:, a] / r, n) for a in range(3)]
    sums = np.stack(sums).astype(np.float32).reshape(9, ACROSS, DOWN)
    many = many.reshape(ACROSS, DOWN)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nan_to_num(sums[6:] / many)              # one over the distance, times the direction
    a = (np.arange(ACROSS) + 0.5) * 2 * np.pi / ACROSS
    e = (np.arange(DOWN) + 0.5) * np.pi / DOWN
    way = np.stack((np.cos(a)[:, None] * np.sin(e), np.sin(a)[:, None] * np.sin(e),
                    np.broadcast_to(np.cos(e), (ACROSS, DOWN)))).astype(np.float32)
    inverse = np.nan_to_num(sum(way[c] * mean[c] for c in range(3)))   # of each cell's readings
    ci, cj = np.nonzero(fill)
    base = 1 / view[ci, cj]
    plane = way[:, ci, cj] * base                          # at first: facing the lidar
    across, down = _slopes(np.log(view))
    lean = np.nan_to_num(np.clip(np.stack((across[ci, cj], down[ci, cj])), -0.3, 0.3))
    noise = 0.006 + 0.004 / base
    out = base.copy()
    for turn in range(FITS):
        H = np.zeros((9, len(ci)), np.float32)
        total, possible, rough = (np.zeros(len(ci), np.float32) for _ in range(3))
        for u in range(-PATCH, PATCH + 1):
            for v in range(-PATCH, PATCH + 1):
                if u * u + v * v > PATCH * PATCH + 1:
                    continue
                ni, nj = (ci + u) % ACROSS, cj + v
                inside = (nj >= 0) & (nj < DOWN)
                nj = np.clip(nj, 0, DOWN - 1)
                has = many[ni, nj]
                there = inverse[ni, nj]
                expect = base * np.exp(-lean[0] * u - lean[1] * v) if turn == 0 \
                    else (plane * way[:, ni, nj]).sum(axis=0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    off = np.abs(1 / there - 1 / expect) / noise
                loose = 5.0 if turn == 0 else 2.5
                w = np.exp(-(u * u + v * v) / (2 * SPREAD ** 2)) * np.where(
                    inside & (has > 0) & (there > 0) & (expect > 0), 1 / (1 + (off / loose) ** 4), 0)
                w = np.nan_to_num(w) * np.minimum(has, 12) / np.maximum(has, 1)
                full = np.exp(-(u * u + v * v) / (2 * SPREAD ** 2)) * (inside & (has > 0) & (there > 0))
                possible += full
                rough += full * np.minimum(np.nan_to_num(off, nan=4.0, posinf=4.0), 4)
                H += w * sums[:, ni, nj]
                total += w * has
        # Few or lined-up readings can't tell a slant: lean on the guess before.
        A = np.empty((len(ci), 3, 3))
        for c, (p, q) in enumerate(pairs):
            A[:, p, q] = A[:, q, p] = H[c]
        hold = 0.5 * (np.pi / DOWN) ** 2
        g = H[6:].T + hold * plane.T
        A += np.eye(3) * hold
        plane = np.linalg.solve(A, g[:, :, None])[:, :, 0].T.astype(np.float32)
        out = (plane * way[:, ci, cj]).sum(axis=0)
    good = (total > 1.5) & (out > 0) & (np.abs(base / np.maximum(out, 1e-6) - 1) < 0.08)
    # Only smooth things are smoothed. Where the readings stray from the patch, it's detail.
    smooth = np.clip((ROUGH - rough / np.maximum(possible, 1e-6)) / (0.5 * ROUGH), 0, 1)
    out = base + smooth * (out - base)
    new = view.copy()
    new[ci[good], cj[good]] = 1 / out[good]
    return new


def _averaged(key, r):
    order = np.lexsort((r, key))
    key, r = key[order], r[order]
    cells, first, count = np.unique(key, return_index=True, return_counts=True)
    middle = np.repeat(r[first + count // 2], count)
    # At an edge some readings are near and some far. Average only those on the same side.
    near = np.abs(r - middle) < 0.03 + 0.02 * middle
    which = np.repeat(np.arange(len(cells)), count)
    view = np.full(ACROSS * DOWN, np.nan)
    view[cells] = np.bincount(which, near) / np.bincount(which, r * near)
    view = view.reshape(ACROSS, DOWN)
    # Between slices, and between the readings of one slice. One over the distance runs
    # in a straight line along any flat surface, however slanted, so that's what is filled.
    wide, tall = round(ACROSS / 46), round(DOWN / 27)
    view = np.concatenate((view[-wide - 3:], view, view[:wide + 3]))
    view = _between(view, wide)
    view = _between(view.T, tall).T
    return 1 / _between(view, wide)[wide + 3:-wide - 3]


TILTS = 2


def _between(view, reach):
    """Fill gaps of up to reach cells down the columns, unless there's an edge across them."""
    n = len(view)
    row = np.broadcast_to(np.arange(n)[:, None], view.shape)
    col = np.broadcast_to(np.arange(view.shape[1]), view.shape)
    have = np.isfinite(view)
    above = np.maximum.accumulate(np.where(have, row, -1), axis=0)
    below = np.minimum.accumulate(np.where(have, row, n)[::-1], axis=0)[::-1]
    gap = below - above
    ok = ~have & (above >= 0) & (below < n) & (gap <= reach + 1)
    a, b = view[above[ok], col[ok]], view[below[ok], col[ok]]
    t = (row[ok] - above[ok]) / gap[ok]
    out = view.copy()
    ratio = np.maximum(a, b) / np.minimum(a, b)
    out[ok] = np.where(ratio < 1.04 + 0.03 * gap[ok] * 600 / ACROSS, a + (b - a) * t, np.nan)
    return out


def _slopes(log):
    """How fast the view changes from cell to cell: (across, down)."""
    def slope(a, b):
        a, b = np.where(np.isfinite(a), a, b), np.where(np.isfinite(b), b, a)
        # An edge on one side: take the flatter side.
        return np.where(np.abs(a - b) > 0.12, np.where(np.abs(a) < np.abs(b), a, b), (a + b) / 2)
    ends = np.full((ACROSS, 1), np.nan)
    d = np.diff(log, axis=1)
    return (slope(np.roll(log, -1, 0) - log, log - np.roll(log, 1, 0)),
            slope(np.hstack((d, ends)), np.hstack((ends, d))))


def _facing(view):
    """How squarely each cell's surface faces the lidar, from 0 (edge on) to 1."""
    across, along = _slopes(np.log(view))
    middle = (np.arange(DOWN) + 0.5) * np.pi / DOWN
    across = np.nan_to_num(across * ACROSS / (2 * np.pi) / np.sin(middle))
    along = np.nan_to_num(along * DOWN / np.pi)
    return np.maximum(1 / np.sqrt(1 + across ** 2 + along ** 2), 0.15)


def _look(view, a, d):
    """The view between its cells, or the nearest cell where there's an edge."""
    a, d = a - 0.5, np.clip(d - 0.5, 0, DOWN - 1.001)
    i, j = np.floor(a).astype(np.int32), np.floor(d).astype(np.int32)
    u, v = (a - i).astype(np.float32), (d - j).astype(np.float32)
    i0, i1 = i % ACROSS, (i + 1) % ACROSS
    c = np.stack((view[i0, j], view[i1, j], view[i0, j + 1], view[i1, j + 1]))
    smooth = (c.max(axis=0) - c.min(axis=0)) < 0.04 + 0.05 * c[0]
    out = np.where(smooth, (c[0] * (1 - u) + c[1] * u) * (1 - v) + (c[2] * (1 - u) + c[3] * u) * v,
                   view[np.where(u > 0.5, i1, i0), j + (v > 0.5)])
    return out


def face_like(new, old):
    """Turn a rebuilt scan so that the room faces the way it did in the old one.

    An old scan that had been un-mirrored by hand gets mirrored again.
    """
    target = _view(old)
    best = None
    for mirror in (1, -1):
        view = _view(new * [mirror, 1, 1])
        for i in range(0, ACROSS, 2):
            gap = np.abs(np.roll(view, i, axis=0) - target)
            score = np.nanmean(np.minimum(gap, 0.4)) + 0.4 * np.isnan(gap).mean()
            if best is None or score < best[0]:
                best = score, mirror, i
    _, mirror, i = best
    a = 2 * np.pi * i / ACROSS
    p = new * [mirror, 1, 1]
    return np.column_stack((p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a),
                            p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a), p[:, 2]))


def _look(view, a, d):
    """The view between its cells, or the nearest cell where there's an edge."""
    a, d = a - 0.5, np.clip(d - 0.5, 0, DOWN - 1.001)
    i, j = np.floor(a).astype(np.int32), np.floor(d).astype(np.int32)
    u, v = (a - i).astype(np.float32), (d - j).astype(np.float32)
    i0, i1 = i % ACROSS, (i + 1) % ACROSS
    near = np.where(u > 0.5, i1, i0), j + (v > 0.5)
    c = np.stack((view[i0, j], view[i1, j], view[i0, j + 1], view[i1, j + 1]))
    smooth = c.max(axis=0) < 1.15 * c.min(axis=0)
    c = 1 / c
    mixed = 1 / ((c[0] * (1 - u) + c[1] * u) * (1 - v) + (c[2] * (1 - u) + c[3] * u) * v)
    return np.where(smooth, mixed, view[near]), near


def _fuse(scans, low, high, size):
    """The room as a grid: distance to the surface in front of it, NaN where nobody looked.

    Only worked out near surfaces, which is a few percent of the room.
    """
    shape = np.ceil((high - low) / size).astype(int) + 1
    trunc = 3.2 * size
    views = [(v.astype(np.float32), _facing(v).astype(np.float32), o)
             for v, o in ((_view(points - origin), origin) for points, origin in scans)]

    def gaps(where, view, facing, o):
        X, Y, Z = (low + where * size - o).astype(np.float32).T
        r = np.sqrt(X * X + Y * Y + Z * Z)
        seen, cell = _look(view, (np.arctan2(Y, X) / (2 * np.pi)) % 1 * ACROSS,
                           np.arccos(np.clip(Z / np.maximum(r, 1e-6), -1, 1)) / np.pi * DOWN)
        return seen, r, facing[cell]

    # The blocks of the grid that any scan's view passes through.
    blocks = np.ceil(shape / BLOCK).astype(int)
    busy = np.zeros(blocks, bool)
    for view, _, o in views:
        i, j = np.nonzero(np.isfinite(view))
        a, d = (i + 0.5) * 2 * np.pi / ACROSS, (j + 0.5) * np.pi / DOWN
        way = np.stack((np.sin(d) * np.cos(a), np.sin(d) * np.sin(a), np.cos(d)), 1)
        for more in np.arange(-1, 1.01, 0.5) * trunc:
            at = np.floor((o - low + way * (view[i, j] + more)[:, None]) / size / BLOCK).astype(int)
            at = at[((at >= 0) & (at < blocks)).all(axis=1)]
            busy[tuple(at.T)] = True
    for axis in range(3):                     # and their neighbours
        wide = np.moveaxis(busy, axis, 0)
        wide[1:], wide[:-1] = wide[1:] | wide[:-1], wide[:-1] | wide[1:]
    field = np.full(shape, np.nan, np.float32)
    inside = np.stack(np.meshgrid(*[np.arange(BLOCK)] * 3, indexing="ij"), -1).reshape(-1, 3)
    corners = np.argwhere(busy) * BLOCK
    for k in range(0, len(corners), 1500):    # some at a time keeps memory small
        progress.at(0.1 + 0.9 * k / len(corners))
        where = (corners[k:k + 1500, None] + inside).reshape(-1, 3)
        where = where[(where < shape).all(axis=1)]
        total, weight = np.zeros(len(where), np.float32), np.zeros(len(where), np.float32)
        for view, facing, o in views:
            seen, r, square = gaps(where, view, facing, o)
            gap = (seen - r) * square         # straight to the surface, not along the beam
            ok = np.isfinite(gap) & (gap > -trunc)
            w = np.where(ok, square / (0.5 + seen ** 2 / 4), 0)
            total += np.where(ok, w * np.minimum(gap, trunc), 0)
            weight += w
        field[tuple(where.T)] = np.where(weight > 0, total / np.maximum(weight, 1e-9), np.nan)
    return field


def _skin(field, low, size):
    """The surface between front (above 0) and back (below 0): (points, triangles)."""
    ends = [slice(None, -1), slice(1, None)]
    corner = [field[a, b, c] for a in ends for b in ends for c in ends]
    # Look for the surface sheet by sheet, to keep memory small.
    cells = []
    for start in range(0, len(field) - 1, 32):
        part = [c[start:start + 32] for c in corner]
        front = np.sum([c > 0 for c in part], axis=0, dtype=np.int8)
        back = np.sum([c <= 0 for c in part], axis=0, dtype=np.int8)
        cells.append(np.argwhere((front > 0) & (back > 0) & (front + back == 8)) + [start, 0, 0])
    cells = np.concatenate(cells)
    if not len(cells):
        return np.empty((0, 3)), np.empty((0, 3), int)
    v = np.stack([c[tuple(cells.T)] for c in corner], 1).astype(float)
    spots = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], float)
    total, n = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for p in range(8):
        for q in range(p + 1, 8):
            if bin(p ^ q).count("1") == 1:
                cross = (v[:, p] > 0) != (v[:, q] > 0)
                t = np.where(cross, v[:, p] / np.where(cross, v[:, p] - v[:, q], 1), 0)
                total += np.where(cross[:, None], spots[p] + t[:, None] * (spots[q] - spots[p]), 0)
                n += cross
    points = low + (cells + total / n[:, None]) * size
    number = np.full(corner[0].shape, -1, np.int32)
    number[tuple(cells.T)] = np.arange(len(cells))
    faces = []
    for axis in range(3):                     # one quad for every grid edge that crosses it
        one, two = (axis + 1) % 3, (axis + 2) % 3
        here = np.moveaxis(field, (axis, one, two), (0, 1, 2))
        num = np.moveaxis(number, (axis, one, two), (0, 1, 2))
        a, b = here[:-1, 1:-1, 1:-1], here[1:, 1:-1, 1:-1]
        cross = np.isfinite(a) & np.isfinite(b) & ((a > 0) != (b > 0))
        i, j, k = np.nonzero(cross)
        quad = np.stack((num[i, j, k], num[i, j + 1, k], num[i, j + 1, k + 1], num[i, j, k + 1]), 1)
        flip = a[i, j, k] > 0
        ok = (quad >= 0).all(axis=1)
        quad, flip = quad[ok], flip[ok]
        quad[flip] = quad[flip][:, ::-1]
        faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    return points, np.concatenate(faces)


def _pack(points, faces):
    """Leave out points that no triangle uses."""
    used, back = np.unique(faces, return_inverse=True)
    return points[used], back.reshape(-1, 3)


def _pieces(count, faces):
    """Number the separate pieces of a surface: one number per point."""
    a = np.concatenate((faces[:, 0], faces[:, 1]))
    b = np.concatenate((faces[:, 1], faces[:, 2]))
    label = np.arange(count)
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, label[a], low)
        np.minimum.at(new, label[b], low)
        new = new[new]
        if (new == label).all():
            return label
        label = new


def _smooth(points, faces, rounds=10):
    """Take out the grid's own roughness without shrinking anything."""
    a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    n = np.maximum(np.bincount(a, minlength=len(points)) + np.bincount(b, minlength=len(points)), 1)
    for _ in range(rounds):
        for much in (0.5, -0.53):
            mean = np.stack([np.bincount(a, points[b, k], len(points))
                             + np.bincount(b, points[a, k], len(points)) for k in range(3)], 1) / n[:, None]
            points = points + much * (mean - points)
    return points


def _behind(points, origin, walls):
    """Whether a wall stands between the lidar and a point: seen in a mirror, or outside."""
    p = points[:, :2] - origin[:2]
    out = np.zeros(len(points), bool)
    for x1, y1, x2, y2 in np.asarray(walls).reshape(-1, 4) - np.tile(origin[:2], 2):
        det = p[:, 0] * (y2 - y1) - p[:, 1] * (x2 - x1)
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        far = (x1 * (y2 - y1) - y1 * (x2 - x1)) / det
        part = (x1 * p[:, 1] - y1 * p[:, 0]) / det
        gone = np.hypot(*p.T) * (1 - far)
        out |= (far > 0) & (gone > 0.03) & (part > -0.03) & (part < 1.03)
    return out


def _hung(scans, every, walls, ceiling):
    """The surface of what hangs from the ceiling in strands, or None."""
    loose = every[strands.hanging(every, ceiling, walls)]
    origin = scans[0][1]
    loose = loose[np.hypot(*(loose - origin)[:, :2].T) < 4]
    if len(walls):
        loose = loose[~np.all([_behind(loose, o, walls) for _, o in scans], axis=0)]
    pieces, radius = strands.find(loose, origin, ceiling)
    if not len(pieces):
        return None
    size = 0.008
    low = pieces.min(axis=(0, 1)) - radius - 4 * size
    grid = np.ceil((pieces.max(axis=(0, 1)) + radius + 4 * size - low) / size).astype(int) + 1
    points, faces = _skin(strands.field(pieces, radius, low, grid, size), low, size)
    return (_smooth(points, faces, 3), faces) if len(faces) else None


def furniture(scans, room, size=0.01, whole=False):
    """Everything in a room but its walls, floor and ceiling: (points, triangles).

    whole: the walls, floor and ceiling too, just as they were scanned.
    """
    while True:
        try:
            return _furniture(scans, room, size, whole)
        except MemoryError:
            size *= 1.6
            if size > 0.05:
                raise


def _furniture(scans, room, size, whole):
    points, faces, hung = _solid(scans, room, size, whole)
    if hung:
        faces = np.concatenate((faces, hung[1] + len(points)))
        points = np.concatenate((points, hung[0]))
    return points.astype(np.float32), faces.astype(np.uint32)


def _solid(scans, room, size, whole):
    """
    scans: [(points, (x, y, z) of the lidar), ...]. room: from room.build.
    """
    scans = [(np.asarray(p, float), np.asarray(o, float)) for p, o in scans]
    walls = np.array(room["walls"]).reshape(-1, 4)
    every = np.concatenate([p for p, _ in scans])
    hung = None
    if size <= FINE:                          # paper chains and the like are drawn as strands
        with progress.span(0, 0.28):
            hung = _hung(scans, every, walls, room["ceiling"])
        if hung:
            scans = [(p[~strands.hanging(p, room["ceiling"], walls)], o) for p, o in scans]
    low, high = (np.percentile(every[:, :2], q, axis=0) for q in (0.3, 99.7))
    low = np.append(low - 0.15, room["floor"] - 0.06)
    high = np.append(high + 0.15, room["ceiling"] + 0.06)
    size = max(size, float((np.prod(high - low) / MOST) ** (1 / 3)))
    with progress.span(0.28, 0.58):
        grid = _fuse(scans, low, high, size)
    points, faces = _skin(grid, low, size)
    del grid
    progress.at(0.8)
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), int), hung
    # Leave out what the crisp walls, floor and ceiling already show.
    if whole:
        walls = walls[:0]
    plain = (points[:, 2] < room["floor"] + 0.05) | (points[:, 2] > room["ceiling"] - 0.09)
    for x1, y1, x2, y2 in walls:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((points[:, 0] - x1) * dx + (points[:, 1] - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        plain |= np.hypot(points[:, 0] - x1 - t * dx, points[:, 1] - y1 - t * dy) < 0.075
    if len(walls):
        plain |= np.all([_behind(points, o, walls) for _, o in scans], axis=0)
    if not whole:
        faces = faces[~plain[faces].all(axis=1)]
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), int), hung
    points, faces = _pack(points, faces)
    # A surface seen edge on is only the gap between something near and what is behind it.
    corner = points[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    facing = np.zeros(len(faces))
    for _, o in scans:
        ray = corner.mean(axis=1) - o
        facing = np.maximum(facing, np.abs((normal * ray).sum(axis=1)) / np.linalg.norm(ray, axis=1))
    faces = faces[facing > 0.17]
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), int), hung
    points, faces = _pack(points, faces)
    piece = _pieces(len(points), faces)[faces[:, 0]]
    area = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                                   points[faces[:, 2]] - points[faces[:, 0]]), axis=1) / 2
    faces = faces[np.bincount(piece, area)[piece] > 0.05]
    if not len(faces):
        return np.empty((0, 3)), np.empty((0, 3), int), hung
    points, faces = _pack(points, faces)
    progress.at(0.9)
    return _smooth(points, faces), faces, hung
