"""Tidies a point cloud: strays out, surfaces flat, dots evenly spaced."""
import numpy as np

SPACING = 0.03       # metres between the finished dots


def _count_near(cells):
    """For each row of whole numbers, how many rows are in the same or a touching cell."""
    cells = cells - cells.min(axis=0) + 1
    size = cells.max(axis=0) + 2
    key = (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]
    names, count = np.unique(key, return_counts=True)
    total = np.zeros(len(key), int)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                other = key + (a * size[1] + b) * size[2] + c
                at = np.minimum(np.searchsorted(names, other), len(names) - 1)
                total += np.where(names[at] == other, count[at], 0)
    return total


def _supported(points, origin):
    """True for points with company, as seen from the lidar that measured them.

    Dots spread out with distance, so near and far walls are judged by direction and
    by relative distance, not by how many dots fit in a box.
    """
    p = points - [*origin, 0]
    far = np.maximum(np.linalg.norm(p, axis=1), 0.05)
    flat = np.hypot(p[:, 0], p[:, 1])
    # Cells keep the same width near the top, where directions bunch up.
    row = np.floor(np.degrees(np.arctan2(p[:, 2], flat)) / 2.0)
    ring = np.maximum(np.cos(np.radians(np.minimum(np.abs(row * 2.0 + 1), 88))), 0.03)
    column = np.floor(np.degrees(np.arctan2(p[:, 1], p[:, 0])) * ring / 2.0)
    depth = np.floor(np.log(far) / 0.06)
    near = _count_near(np.column_stack((column, row, depth)).astype(np.int64))
    return near >= max(5, 0.15 * np.median(near))


def _within(points, outlines, margin=0.35, size=0.1):
    """True for points above the floor plan, which leaves out reflections beyond walls."""
    every = np.concatenate([np.array(edge) for _, edge in outlines])
    low = every.min(axis=0) - 1
    shape = np.ceil((every.max(axis=0) + 1 - low) / size).astype(int)
    xs, ys = (low[k] + (np.arange(shape[k]) + 0.5) * size for k in (0, 1))
    mask = np.zeros(shape, bool)
    for _, edge in outlines:
        inside = np.zeros(shape, bool)
        for (x1, y1), (x2, y2) in zip(edge, edge[1:] + edge[:1]):
            rows = (y1 > ys) != (y2 > ys)
            if rows.any():
                inside[:, rows] ^= xs[:, None] < x1 + (ys[rows] - y1) * (x2 - x1) / (y2 - y1)
        mask |= inside
    for _ in range(int(round(margin / size))):
        grown = mask.copy()
        grown[1:] |= mask[:-1]
        grown[:-1] |= mask[1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:, :-1] |= mask[:, 1:]
        mask = grown
    ij = np.floor((points[:, :2] - low) / size).astype(int)
    ok = ((ij >= 0) & (ij < shape)).all(axis=1)
    out = np.zeros(len(points), bool)
    out[ok] = mask[ij[ok, 0], ij[ok, 1]]
    return out


def _flatten(points, size, shift):
    """Press the points of each small box onto the plane that fits them best."""
    cells = np.floor(points / size + shift).astype(np.int64)
    _, which = np.unique(cells, axis=0, return_inverse=True)
    which = which.ravel()
    count = np.bincount(which).astype(float)
    middle = np.column_stack([np.bincount(which, points[:, k]) for k in range(3)]) \
        / count[:, None]
    off = points - middle[which]
    spread = np.empty((len(count), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            spread[:, a, b] = spread[:, b, a] = np.bincount(which, off[:, a] * off[:, b]) / count
    sizes, ways = np.linalg.eigh(spread)
    # Only boxes that really hold one thin, wide surface. Corners and clutter stay put.
    flat = (count >= 10) & (sizes[:, 0] < 0.025 ** 2) & (sizes[:, 1] > 6 * sizes[:, 0]) \
        & (sizes[:, 1] > (0.12 * size) ** 2)
    normal = ways[:, :, 0]
    away = (off * normal[which]).sum(axis=1)
    return points - (away * flat[which] * 0.9)[:, None] * normal[which]


def clean(scans, room=None):
    """scans: [(cloud, (x, y)), ...]. room: the solid room, if one could be built."""
    kept = [c[_supported(c, o)] if len(c) > 200 else c for c, o in scans]
    points = np.concatenate(kept)
    lidar = np.concatenate([np.tile(np.asarray(o, float), (len(c), 1))
                            for c, (_, o) in zip(kept, scans)])
    if room and room["outlines"]:
        keep = _within(points, room["outlines"])
        points, lidar = points[keep], lidar[keep]
    if len(points) < 50:
        return np.concatenate([c for c, _ in scans])
    for size, shift in ((0.4, 0.0), (0.4, 0.5), (0.25, 0.25), (0.25, 0.75)):
        points = _flatten(points, size, shift)
    if room:
        inside = (points[:, 2] > room["floor"] + 0.05) & (points[:, 2] < room["ceiling"] - 0.03)
        for x1, y1, x2, y2 in room["walls"]:         # and straight onto the walls
            way = np.array([x2 - x1, y2 - y1])
            length = np.hypot(*way)
            way = way / length
            rel = points[:, :2] - [x1, y1]
            along, side = rel @ way, rel @ [-way[1], way[0]]
            # Just behind a wall, seen from the lidar, is a second copy of that wall.
            front = np.sign((lidar - [x1, y1]) @ [-way[1], way[0]])
            on = inside & (along > -0.05) & (along < length + 0.05) \
                & (np.abs(side) < 0.08) | inside & (along > 0) & (along < length) \
                & (side * front < 0) & (np.abs(side) < 0.3)
            points[on, :2] -= np.outer(side[on], [-way[1], way[0]])
    # One dot per small box, in the middle of the dots it replaces.
    _, which = np.unique(np.floor(points / SPACING).astype(np.int64), axis=0,
                         return_inverse=True)
    which = which.ravel()
    count = np.bincount(which)
    return np.column_stack([np.bincount(which, points[:, k]) / count for k in range(3)])
