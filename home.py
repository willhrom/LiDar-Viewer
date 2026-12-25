"""A made-up home to walk through, for trying the walk map without a lidar."""
import numpy as np

# Walls as x1, y1, x2, y2 in metres. Gaps are doorways.
WALLS = np.array([
    (0, 0, 11, 0), (11, 0, 11, 8), (11, 8, 0, 8), (0, 8, 0, 0),
    (4.5, 0, 4.5, 1.6), (4.5, 2.5, 4.5, 3.4), (0, 3.4, 1.4, 3.4), (2.3, 3.4, 6.0, 3.4),
    (6.9, 3.4, 11, 3.4), (0, 4.7, 2.0, 4.7), (2.9, 4.7, 6.4, 4.7), (7.3, 4.7, 9.6, 4.7),
    (5.0, 4.7, 5.0, 8), (9.6, 4.7, 9.6, 5.6), (9.6, 6.5, 9.6, 8),
    # furniture
    (0.3, 0.3, 2.3, 0.3), (2.3, 0.3, 2.3, 1.2), (2.3, 1.2, 0.3, 1.2), (0.3, 1.2, 0.3, 0.3),
    (7.6, 1.2, 9.2, 1.2), (9.2, 1.2, 9.2, 2.1), (9.2, 2.1, 7.6, 2.1), (7.6, 2.1, 7.6, 1.2),
    (0.4, 6.0, 0.4, 7.7), (0.4, 7.7, 2.4, 7.7), (2.4, 7.7, 2.4, 6.0), (2.4, 6.0, 0.4, 6.0),
    (6.2, 7.0, 7.8, 7.0), (7.8, 7.0, 7.8, 7.7), (7.8, 7.7, 6.2, 7.7), (6.2, 7.7, 6.2, 7.0)])
ROUTE = np.array([
    (3.4, 1.9), (5.6, 2.0), (6.5, 2.5), (6.45, 4.0), (6.85, 4.4), (6.85, 5.8), (8.9, 6.05),
    (10.2, 6.1), (8.9, 6.0), (6.85, 5.8), (6.85, 4.2), (4.0, 4.05), (2.45, 4.2), (2.5, 5.4),
    (3.8, 6.4), (2.5, 5.4), (2.4, 4.1), (1.85, 3.9), (1.85, 2.6), (3.4, 1.9)])


def ranges(x, y, angles):
    """Distance to the nearest wall along each angle, in radians."""
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    x1, y1, x2, y2 = WALLS.T
    x, y = np.reshape(x, (-1, 1)), np.reshape(y, (-1, 1))
    ex, ey = x2 - x1, y2 - y1
    with np.errstate(divide="ignore", invalid="ignore"):
        det = dx * ey - dy * ex
        far = ((x1 - x) * ey - (y1 - y) * ex) / det
        part = ((x1 - x) * dy - (y1 - y) * dx) / det
    return np.where((far > 0) & (part >= 0) & (part <= 1), far, np.inf).min(axis=1)


_LEGS = np.hypot(*np.diff(ROUTE, axis=0).T)
_MARKS = np.concatenate(([0], np.cumsum(_LEGS)))
_FINE = np.arange(0, _MARKS[-1], 0.05)
_TRACK = np.column_stack([np.interp(_FINE, _MARKS, ROUTE[:, k]) for k in (0, 1)])
_SMOOTH = np.ones(13) / 13
_TRACK = np.column_stack([np.convolve(np.pad(t, 6, mode="edge"), _SMOOTH, "valid")
                          for t in _TRACK.T])
_HEADING = np.unwrap(np.arctan2(np.gradient(_TRACK[:, 1]), np.gradient(_TRACK[:, 0])))
_HEADING = np.convolve(np.pad(_HEADING, 12, mode="edge"), np.ones(25) / 25, "valid")
SECONDS = _MARKS[-1] / 0.7   # at a slow walk


def pose(t):
    """Where the walker is after t seconds: x, y, heading in radians."""
    s = np.clip(np.asarray(t, float) * 0.7, 0, _FINE[-1])
    sway = 0.05 * np.sin(np.asarray(t, float) * 5)
    return (np.interp(s, _FINE, _TRACK[:, 0]), np.interp(s, _FINE, _TRACK[:, 1]),
            np.interp(s, _FINE, _HEADING) + sway)


def turn(start, end, count=500, noise=0.01, rng=np.random):
    """One lidar turn while walking from time start to end: [(degrees, mm), ...]."""
    a = np.arange(count) * 360 / count
    x, y, h = pose(start + (end - start) * a / 360)
    d = ranges(x, y, h - np.radians(a)) + rng.normal(0, noise, count)
    keep = d < 11.8
    return list(zip(a[keep].tolist(), (d[keep] * 1000).tolist()))
