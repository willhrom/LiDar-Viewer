"""Follows the lidar by fitting each turn's surfaces onto the walls seen so far.

Every reading that lies on a surface is slid only straight toward that surface, never
along it. So a hallway's long walls fix the sideways position and the heading, and how
far along the hallway the lidar is comes from the things that really show it: door
frames, corners and the far end. Each fit also says how well it is pinned down in each
direction, which matters when the whole path is pulled together afterwards.
"""
import numpy as np

SIZE = 0.10                  # squares that each hold one piece of wall per side
NOISE = 0.03                 # metres. Readings much further off than this count less
PRIOR = np.array([1 / 0.03 ** 2, 1 / 0.03 ** 2, 1 / np.radians(2.5) ** 2])
SURE = 1 / 0.02 ** 2 / 6     # readings side by side aren't independent


def normals(points, ordered_from=(0.0, 0.0)):
    """Which way the surface faces at each point, toward the lidar: (vectors, known).

    points must be in the order they were measured.
    """
    n = len(points)
    out, known = np.zeros((n, 2)), np.zeros(n, bool)
    away = np.hypot(*points.T)
    for w in (2, 4, 7):
        if n < 2 * w + 3:
            break
        a, b = np.roll(points, w, axis=0), np.roll(points, -w, axis=0)
        chord = b - a
        size = np.hypot(*chord.T)
        unit = chord / np.maximum(size, 1e-6)[:, None]
        worst = np.zeros(n)
        for k in range(-w + 1, w):
            off = np.roll(points, -k, axis=0) - a
            worst = np.maximum(worst, np.abs(off[:, 0] * unit[:, 1] - off[:, 1] * unit[:, 0]))
        ok = ~known & (size > 0.07) & (size < 0.25 + 0.16 * w * 0.0126 * 5 * away) \
            & (worst < 0.010 + 0.004 * away)
        out[ok] = np.column_stack((-unit[ok, 1], unit[ok, 0]))
        known |= ok
    out[(out * points).sum(axis=1) > 0] *= -1
    return out, known


def _side(n):
    """0 to 3: which of four ways a surface mostly faces."""
    flat = np.abs(n[:, 0]) > np.abs(n[:, 1])
    return np.where(flat, n[:, 0] > 0, 2 + (n[:, 1] > 0)).astype(int)


class Surfaces:
    """Pieces of wall, each the average of the readings in one square and one direction."""

    def __init__(self, points, facing, center, reach=13.0):
        self.low = np.asarray(center, float) - reach
        self.n = int(2 * reach / SIZE)
        ij = np.floor((points - self.low) / SIZE).astype(int)
        ok = ((ij > 0) & (ij < self.n - 1)).all(axis=1)
        points, facing, ij = points[ok], facing[ok], ij[ok]
        key = (ij[:, 0] * self.n + ij[:, 1]) * 4 + _side(facing)
        total = self.n * self.n * 4
        self.count = np.bincount(key, minlength=total)
        some = np.maximum(self.count, 1)
        self.mean = np.stack([np.bincount(key, points[:, k], total) / some for k in (0, 1)], 1)
        way = np.stack([np.bincount(key, facing[:, k], total) for k in (0, 1)], 1)
        self.way = way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]

    def match(self, p, n, gate):
        """For each point: how far off its wall it is, and which way that wall faces."""
        ij = np.floor((p - self.low) / SIZE).astype(int).clip(1, self.n - 2)
        base, side = ij[:, 0] * self.n + ij[:, 1], _side(n)
        keys = np.stack([(base + a * self.n + b) * 4 + side
                         for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)
        way = self.way[keys]
        gap = p[:, None] - self.mean[keys]
        off = (gap * way).sum(axis=2)
        along = np.abs(gap[..., 0] * way[..., 1] - gap[..., 1] * way[..., 0])
        good = (self.count[keys] > 0) & (np.abs(off) < gate) & (along < 0.11) \
            & ((way * n[:, None]).sum(axis=2) > 0.85)
        cost = np.where(good, off ** 2 + 0.1 * along ** 2, np.inf)
        k = cost.argmin(axis=1)
        row = np.arange(len(p))
        return off[row, k], way[row, k], good[row, k]


def fit(walls, points, facing, guess, gate=0.25, prior=PRIOR, rounds=14):
    """Fit surfaces onto walls. Returns (pose, share that fits, information matrix)."""
    pose, center = np.array(guess, float), np.array(guess, float)
    prior = np.zeros(3) if prior is None else prior
    good, H, off = np.zeros(1, bool), np.zeros((3, 3)), np.zeros(1)
    for k in range(rounds):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        R = np.array([[c, s], [-s, c]])
        q = points @ R
        off, way, good = walls.match(q + pose[:2], facing @ R, max(0.08, gate * 0.75 ** k))
        if good.sum() < 25:
            break
        w = 1 / (1 + (off[good] / NOISE) ** 2) ** 2
        way, q = way[good], q[good]
        J = np.column_stack((way, way[:, 1] * q[:, 0] - way[:, 0] * q[:, 1]))
        H = (J.T * w) @ J * SURE
        gone = pose - center
        gone[2] = (gone[2] + np.pi) % (2 * np.pi) - np.pi
        step = np.linalg.solve(H + np.diag(prior + 1e-3),
                               -(J.T * w) @ off[good] * SURE - prior * gone)
        pose += step
        if k > 3 and np.abs(step).max() < 3e-4:
            break
    share = float((good & (np.abs(off) < 0.06)).mean()) if len(good) == len(points) else 0.0
    pose[2] = (pose[2] + np.pi) % (2 * np.pi) - np.pi
    return pose, share, H
