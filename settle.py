"""Straightens a scan that was turned in steps, by a servo or by hand.

A spin scan works out its own tilt and speed. Stepped scans get the same care here:
which way is up, how far the servo really turned, and what is level.
"""
import numpy as np

import spin


def _spread(slices):
    """All points as (slice number, angle in degrees, distance in metres)."""
    parts = []
    for k, (_, points) in enumerate(slices):
        a = np.asarray(points, float).reshape(-1, 2)
        a = a[a[:, 1] >= 150]
        parts.append(np.column_stack((np.full(len(a), k), a[:, 0], a[:, 1] / 1000)))
    return np.concatenate(parts)


def find_up(data):
    """The roll that makes the ceiling and floor flat, and puts the ceiling on top."""
    sample = data[::max(1, len(data) // 60000)]

    def flat(roll):
        z = sample[:, 2] * np.cos(np.radians(sample[:, 1] + roll))
        far = np.abs(z) > 0.3                     # the stand and the table don't count
        return (np.bincount(((z[far] + 15) / 0.02).astype(int).clip(0, 1500)) ** 2.0).sum()
    rolls = np.arange(0, 180, 1.0)
    roll = max(rolls, key=flat)
    roll = max(roll + np.arange(-1.5, 1.51, 0.1), key=flat)
    # The table under the lidar blocks its view downward, so up is the side with more
    # directions that gave a reading. When both sides are open, the nearer one is down.
    side = (data[:, 1] + roll) % 360
    ends = []
    for middle in (0, 180):
        near = np.abs((side - middle + 180) % 360 - 180) < 15
        ends.append((near.sum(), np.median(data[near, 2]) if near.any() else 0))
    (up_count, up), (down_count, down) = ends
    if min(up_count, down_count) < 0.6 * max(up_count, down_count):
        flip = up_count < down_count
    else:
        flip = up < down
    return (roll + (180 if flip else 0) + 180) % 360 - 180


def find_sweep(data, angles, roll):
    """How far the servo really turned for each degree it was asked to turn."""
    across = data[:, 2] * np.sin(np.radians(data[:, 1] + roll))
    up = data[:, 2] * np.cos(np.radians(data[:, 1] + roll))
    keep = (np.abs(up) < 1.4) & (np.abs(across) > 0.7) & (np.abs(across) < 9)
    k, across = data[keep, 0].astype(int), across[keep]
    if len(k) < 3000:
        return 1.0
    pick = np.arange(0, len(k), max(1, len(k) // 20000))
    k, across = k[pick], across[pick]
    asked = np.radians(np.asarray(angles, float))[k]

    def square(scale):
        """How sharply the walls line up in two directions, at the best heading."""
        x, y = -across * np.sin(asked * scale), across * np.cos(asked * scale)
        best = 0
        for q in np.radians(np.arange(0, 90, 1.5)):
            c, s = np.cos(q), np.sin(q)
            best = max(best, sum(
                (np.bincount(((v + 10) / 0.06).astype(int).clip(0, 340)) ** 2.0).sum()
                for v in (x * c + y * s, y * c - x * s)))
        return best
    scales = np.arange(0.66, 1.181, 0.02)
    scores = np.array([square(s) for s in scales])
    top = int(scores.argmax())
    # Only believe a clear peak, away from the ends of the search.
    if top in (0, len(scales) - 1) or scores[top] < 1.12 * square(1.0):
        return 1.0
    return float(max(scales[top] + np.arange(-0.02, 0.021, 0.005), key=square))


def level(points):
    """A small rotation that makes the ceiling level, as a 3 x 3 matrix."""
    z = points[:, 2]
    h, edges = np.histogram(z, np.arange(0.4, 6, 0.04))
    if not h.any():
        return np.eye(3)
    near = np.abs(z - edges[h.argmax()] - 0.02) < 0.12
    p = points[near & (np.hypot(points[:, 0], points[:, 1]) < 4)]
    if len(p) < 500:
        return np.eye(3)
    for _ in range(5):
        A = np.column_stack((p[:, :2], np.ones(len(p))))
        fit = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
        off = np.abs(p[:, 2] - A @ fit)
        keep = off < max(0.02, 2.0 * np.median(off))
        if keep.all() or keep.sum() < 400:
            break
        p = p[keep]
    if np.hypot(*fit[:2]) > np.tan(np.radians(8)):
        return np.eye(3)
    normal = np.array([-fit[0], -fit[1], 1.0])
    normal /= np.linalg.norm(normal)
    v = np.array([normal[1], -normal[0], 0.0])    # turns the normal onto straight up
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + normal[2])


def settle(slices, measured=False):
    """slices: [(asked angle, points), ...]. measured: the angles came from marks.

    Returns a dict with the new slices and everything needed to show them upright.
    """
    data = _spread(slices)
    asked = np.array([a for a, _ in slices], float)
    if len(slices) < 12 or len(data) < 3000:
        return None
    roll = find_up(data)
    sweep = 1.0 if measured else find_sweep(data, asked, roll)
    turns = [(float(k), float(k), points) for k, (_, points) in enumerate(slices)]
    times = np.arange(len(slices), dtype=float)
    degrees, axis, side = spin.straighten(turns, times, asked * sweep, roll)
    return {"slices": [(float(d), points) for d, (_, points) in zip(degrees, slices)],
            "roll": roll, "sweep": sweep, "turned": float(degrees[-1] - degrees[0]), "axis": axis,
            "side": side}
