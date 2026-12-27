"""Finds thin things that hang from the ceiling, such as paper chains, garlands and cables.

A beam is about as wide as they are, so their readings come out as a loose band rather than
a surface. What a band does show well is its middle. So the readings are drawn together
into a line, and the line gets the thickness that the lidar saw from the side.
"""
import numpy as np

import progress

DROP = 0.9           # how far below the ceiling they may hang, in metres
STEP = 0.02


def hanging(points, ceiling, walls=(), clear=0.03):
    """Which readings are on something that hangs free: close to the ceiling, nothing below."""
    under = ceiling - points[:, 2]
    band = (under > clear) & (under < DROP)
    if band.sum() < 50:
        return np.zeros(len(points), bool)
    low = points[:, :2].min(axis=0) - 0.3
    ij = ((points[:, :2] - low) / 0.08).astype(int) + 1
    shape = ij.max(axis=0) + 2
    below = (under > DROP + 0.05) & (under < 1.75)
    count = np.bincount(ij[below, 0] * shape[1] + ij[below, 1], minlength=shape.prod()).reshape(shape)
    near = sum(np.roll(count, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))
    band &= near[ij[:, 0], ij[:, 1]] < 4
    for x1, y1, x2, y2 in walls:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((points[:, 0] - x1) * dx + (points[:, 1] - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        band &= np.hypot(points[:, 0] - x1 - t * dx, points[:, 1] - y1 - t * dy) > 0.14
    return band


def _near(a, b, reach):
    """For each of a, which of b lie within reach, as weights that fade towards the rim."""
    d = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1) - 2 * a @ b.T
    return np.maximum(1 - d / np.reshape(reach, (-1, 1)) ** 2, 0) ** 2


def _along(spots, weight, others, reach):
    """The middle and the direction of the band around each spot, and how much of a line it is."""
    reach = np.broadcast_to(reach, len(spots))
    middle, way, line = np.empty_like(spots), np.empty_like(spots), np.empty(len(spots))
    pairs = np.array([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])
    products = others[:, pairs[:, 0]] * others[:, pairs[:, 1]]
    for i in range(0, len(spots), 1000):
        part = slice(i, i + 1000)
        w = _near(spots[part], others, reach[part]) * weight
        total = np.maximum(w.sum(axis=1), 1e-9)[:, None]
        m, q = w @ others / total, w @ products / total
        square = np.empty((len(m), 3, 3))
        for c, (a, b) in enumerate(pairs):
            square[:, a, b] = square[:, b, a] = q[:, c] - m[:, a] * m[:, b]
        value, vector = np.linalg.eigh(square)
        middle[part], way[part] = m, vector[:, :, 2]
        line[part] = 1 - value[:, 1] / np.maximum(value[:, 2], 1e-9)
    return middle, way, line


def find(points, origin, ceiling):
    """Strands among the hanging readings: (ends of short straight pieces (n, 2, 3), radius)."""
    none = np.empty((0, 2, 3)), 0.0
    if len(points) < 80:
        return none
    cell = np.floor(points / STEP).astype(np.int64)
    key = (cell[:, 0] * 100003 + cell[:, 1]) * 100003 + cell[:, 2]
    _, which, count = np.unique(key, return_inverse=True, return_counts=True)
    spots = np.stack([np.bincount(which, points[:, a]) / count for a in range(3)], 1)
    if len(spots) > 6000:
        keep = np.random.default_rng(0).permutation(len(spots))[:6000]
        spots, count = spots[keep], count[keep]
    weight = np.sqrt(count)
    # Leave out lone readings, then draw the band together, only ever sideways.
    crowd = np.concatenate([(_near(spots[i:i + 1500], spots, 0.12) > 0).sum(axis=1)
                            for i in range(0, len(spots), 1500)])
    spots, weight, crowd = spots[crowd >= 6], weight[crowd >= 6], crowd[crowd >= 6]
    if len(spots) < 40:
        return none
    line = spots.copy()
    wide = np.clip(0.11 * np.sqrt(40 / crowd), 0.10, 0.20)       # look further where it's sparse
    for turn in range(9):
        progress.at(turn / 12)
        middle, way, straight = _along(line, weight, spots, wide)
        move = middle - line
        line = line + move - (move * way).sum(axis=1)[:, None] * way * (straight > 0.4)[:, None]
    _, way, straight = _along(line, weight, line, np.maximum(wide, 0.13))
    # How thick it looks across the beam. Along the beam the readings smear.
    beam = line - origin
    beam /= np.linalg.norm(beam, axis=1)[:, None]
    across = np.cross(beam, way)
    size = np.linalg.norm(across, axis=1)
    side = np.abs(((spots - line) * across).sum(axis=1)) / np.maximum(size, 1e-6)
    good = (straight > 0.8) & (size > 0.5)
    radius = float(np.clip(1.2 * np.average(side[good], weights=weight[good]), 0.01, 0.025)) \
        if good.sum() > 30 else 0.015
    # One point every two centimetres, then join neighbours that carry on the same way.
    order = np.argsort(-straight)
    left, chosen = np.ones(len(line), bool), []
    for i in order:
        if left[i]:
            chosen.append(i)
            left &= ((line - line[i]) ** 2).sum(axis=1) > 0.02 ** 2
    dots, way, straight = line[chosen], way[chosen], straight[chosen]
    gap = dots[None] - dots[:, None]
    far = np.linalg.norm(gap, axis=2) + np.eye(len(dots)) * 9
    ahead = np.einsum("nka,na->nk", gap, way) / far
    pieces = set()
    for sign in (1, -1):
        toward = ahead * sign
        fits = (far < 0.16) & (toward > 0.8) & ((toward.T * -1 > 0.8) | (toward.T > 0.8) | (straight[None] < 0.6))
        cost = np.where(fits, far * (2 - toward), np.inf)
        best = cost.argmin(axis=1)
        for i in np.flatnonzero(np.isfinite(cost.min(axis=1))):
            pieces.add((min(i, best[i]), max(i, best[i])))
    if not pieces:
        return none
    pieces = np.array(sorted(pieces))
    # Keep only what adds up to a real length.
    group = np.arange(len(dots))
    while True:
        new = group.copy()
        np.minimum.at(new, pieces[:, 0], group[pieces[:, 1]])
        np.minimum.at(new, pieces[:, 1], group[pieces[:, 0]])
        new = new[new]
        if (new == group).all():
            break
        group = new
    length = np.bincount(group[pieces[:, 0]], far[pieces[:, 0], pieces[:, 1]], len(dots))
    pieces = pieces[length[group[pieces[:, 0]]] > 0.25]
    # Take out the wobble: every dot moves towards the middle of the two it's joined to.
    if len(pieces):
        a, b = np.r_[pieces[:, 0], pieces[:, 1]], np.r_[pieces[:, 1], pieces[:, 0]]
        many = np.bincount(a, minlength=len(dots))
        inner = many >= 2
        for turn in range(12):
            mean = np.stack([np.bincount(a, dots[b, c], len(dots)) for c in range(3)], 1)
            dots = np.where(inner[:, None], 0.5 * dots + 0.5 * mean / np.maximum(many, 1)[:, None], dots)
    return np.stack((dots[pieces[:, 0]], dots[pieces[:, 1]]), 1), radius


def field(pieces, radius, low, shape, size):
    """A grid that is below zero inside the strands and above it just outside."""
    out = np.full(shape, np.inf, np.float32)
    long = np.linalg.norm(pieces[:, 1] - pieces[:, 0], axis=1)
    spots = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(d / 0.004) + 1))[:, None]
                            for (a, b), d in zip(pieces, long)])
    reach = int(np.ceil((radius + 2.5 * size) / size))
    cube = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for i in range(0, len(spots), 1500):
        s = spots[i:i + 1500]
        at = np.round((s - low) / size).astype(int)[:, None] + cube
        gap = np.linalg.norm(low + at * size - s[:, None], axis=2) - radius
        ok = ((at >= 0) & (at < shape)).all(axis=2) & (gap < 2.4 * size)
        np.minimum.at(out, tuple(at[ok].T), gap[ok].astype(np.float32))
    return np.where(np.isinf(out), np.nan, out)
