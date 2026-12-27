"""Lines up scans taken from different spots by matching what they both saw."""
import numpy as np

CELL = 0.10
SIZE = 512       # cells across the search grid: 51 m, enough for shifts of 25 m
FINE = 0.05


def ceiling_of(cloud):
    counts, edges = np.histogram(cloud[:, 2], np.arange(0.3, 6, 0.02))
    return float(edges[np.argmax(counts)]) + 0.01


def place(cloud, pose):
    """Move a cloud by pose = (turn in degrees, x, y, z)."""
    turn, x, y, z = pose
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return np.column_stack((cloud[:, 0] * c - cloud[:, 1] * s + x,
                            cloud[:, 0] * s + cloud[:, 1] * c + y, cloud[:, 2] + z))


def unplace(cloud, pose):
    """The other way round: points of the map as the scan at this pose would have them."""
    turn, x, y, z = pose
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    p = cloud - (x, y, z)
    return np.column_stack((p[:, 0] * c + p[:, 1] * s, p[:, 1] * c - p[:, 0] * s, p[:, 2]))


def shared(cloud, others, size=0.05):
    """How much of a scan lies where the others saw something too, of what they could share."""
    def cubes(p, size):
        i = np.floor(p / size).astype(np.int64) + 2000
        return (i[:, 0] * 4000 + i[:, 1]) * 4000 + i[:, 2]
    mine = np.unique(np.floor(cloud / size), axis=0) * size + size / 2
    mine = mine[np.isin(cubes(mine, 0.5), np.unique(cubes(others, 0.5)))]
    return float(np.isin(cubes(mine, size), np.unique(cubes(others, size))).mean()) if len(mine) else 0.0


class Outline:
    """What one scan saw, reduced to upright surfaces on a floor grid."""

    def __init__(self, cloud):
        self.ceiling = ceiling_of(cloud)
        side = int(24 / FINE)
        c = cloud[cloud[:, 2] < self.ceiling - 0.17]
        ij = np.floor((c[:, :2] + 12) / FINE).astype(int)
        ok = ((ij >= 0) & (ij < side)).all(axis=1)
        key, z = ij[ok, 0] * side + ij[ok, 1], c[ok, 2]
        levels = np.zeros((side * side, 10), bool)
        levels[key, np.clip(((z - self.ceiling + 2.17) / 0.2).astype(int), 0, 9)] = True
        top = np.full(side * side, -np.inf)
        np.maximum.at(top, key, z)
        cover = levels.sum(axis=1)
        used = np.flatnonzero(cover >= 2)
        self.xy = np.column_stack((used // side, used % side)) * FINE - 12 + FINE / 2
        self.weight = np.minimum(cover[used], 6) / 6.0
        self.tall = (top[used] > self.ceiling - 0.4) & (cover[used] >= 3)
        # How far the lidar saw in each direction, near the ceiling.
        high = c[c[:, 2] > self.ceiling - 0.9]
        bearing = (np.degrees(np.arctan2(high[:, 1], high[:, 0])) % 360).astype(int) % 360
        self.reach = np.zeros(360)
        reach = np.hypot(high[:, 0], high[:, 1])
        for b in np.unique(bearing):
            mine = reach[bearing == b]
            if len(mine) >= 4:
                self.reach[b] = np.percentile(mine, 75)
        self.reach = np.minimum(self.reach, np.minimum(np.roll(self.reach, 1),
                                                       np.roll(self.reach, -1)))

    def sees_through(self, xy):
        """True for places that this scan looked straight past."""
        b = (np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360).astype(int) % 360
        return np.hypot(xy[:, 0], xy[:, 1]) < self.reach[b] - 0.45


def _turned(xy, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.column_stack((xy[:, 0] * c - xy[:, 1] * s, xy[:, 0] * s + xy[:, 1] * c))


def _paint(xy, weight, cell, size):
    ij = np.floor(xy / cell).astype(int) + size // 2
    ok = ((ij >= 0) & (ij < size)).all(axis=1)
    grid = np.zeros((size, size))
    np.maximum.at(grid, (ij[ok, 0], ij[ok, 1]), weight[ok])
    return grid


def _blur(grid, times):
    for _ in range(times):
        for axis in (0, 1):
            grid = grid * 0.5 + (np.roll(grid, 1, axis) + np.roll(grid, -1, axis)) * 0.25
    return grid


def find_poses(placed, new, limit=6):
    """Find where a new scan fits.

    placed: [(Outline, pose), ...] for the scans already on the map.
    Returns [(score, pose), ...], best first. Scores are metres of matching walls,
    less a penalty for walls standing where another scan saw open space.
    """
    old_xy = np.concatenate([_turned(o.xy, p[0]) + p[1:3] for o, p in placed])
    old_weight = np.concatenate([o.weight for o, _ in placed])
    center = (old_xy.min(axis=0) + old_xy.max(axis=0)) / 2
    target = np.conj(np.fft.rfft2(_blur(_paint(old_xy - center, old_weight, CELL, SIZE), 1)))
    rough = []
    for turn in np.arange(0, 360, 3.0):
        grid = _paint(_turned(new.xy, turn), new.weight, CELL, SIZE)
        match = np.fft.irfft2(np.conj(np.fft.rfft2(grid) * target), (SIZE, SIZE))
        for _ in range(4):
            i, j = np.unravel_index(np.argmax(match), match.shape)
            rough.append((match[i, j], turn, i, j))
            match[np.ix_(np.arange(i - 4, i + 5) % SIZE, np.arange(j - 4, j + 5) % SIZE)] = 0
    rough.sort(reverse=True)

    size = int(40 / FINE)
    near = _paint(old_xy - center, old_weight, FINE, size)
    near = _blur(near, 3)
    near /= max(near.max(), 1e-9)

    def matched(turn, x, y):
        ij = np.floor((_turned(new.xy, turn) + (x, y) - center) / FINE).astype(int) + size // 2
        ok = ((ij >= 0) & (ij < size)).all(axis=1)
        return (near[ij[ok, 0], ij[ok, 1]] * new.weight[ok]).sum()

    def conflicts(turn, x, y):
        walls = _turned(new.xy[new.tall], turn) + (x, y)
        wrong = 0
        for outline, pose in placed:
            wrong += outline.sees_through(_turned(walls - pose[1:3], -pose[0])).sum()
            theirs = _turned(outline.xy[outline.tall], pose[0]) + pose[1:3]
            wrong += new.sees_through(_turned(theirs - (x, y), -turn)).sum()
        return wrong

    found = []
    for _, turn, i, j in rough[:60]:
        spot = [turn, ((i + SIZE // 2) % SIZE - SIZE // 2) * CELL + center[0],
                ((j + SIZE // 2) % SIZE - SIZE // 2) * CELL + center[1]]
        if any(_apart(spot, p, 0.25, 4) for _, p in found):
            continue
        best = matched(*spot)
        for turn_step, move in ((2, 0.10), (1, 0.05), (0.5, 0.025), (0.25, 0.0125)):
            for _ in range(12):
                options = [[spot[0] + a, spot[1] + b, spot[2] + c] for a, b, c in
                           ((turn_step, 0, 0), (-turn_step, 0, 0), (0, move, 0),
                            (0, -move, 0), (0, 0, move), (0, 0, -move))]
                values = [matched(*o) for o in options]
                if max(values) <= best:
                    break
                best = max(values)
                spot = options[int(np.argmax(values))]
        score = (best - 0.5 * conflicts(*spot)) * FINE
        if not any(_apart(spot, p, 0.25, 4) for _, p in found):
            found.append((score, spot))
    found.sort(key=lambda f: -f[0])
    level = placed[0][0].ceiling + placed[0][1][3] - new.ceiling  # line up the ceilings
    return [(float(s), (float(p[0] % 360), float(p[1]), float(p[2]), level))
            for s, p in found[:limit]]


def _apart(a, b, distance, degrees):
    """True if two placements are nearly the same."""
    return (np.hypot(a[1] - b[1], a[2] - b[2]) < distance
            and abs((a[0] - b[0] + 180) % 360 - 180) < degrees)


def is_sure(poses):
    """Whether the best placement clearly beats the others."""
    return bool(poses) and poses[0][0] > 1.0 and (
        len(poses) == 1 or poses[1][0] < 0.75 * poses[0][0])
