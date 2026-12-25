"""Maps a floor while the lidar is carried around, held level.

Each turn is matched against the map so far, which gives the lidar's position, and
then added to the map. When the path comes back to a place it has seen before, the
small errors that built up along the way are spread back over the whole path.
"""
import numpy as np

CELL = 0.05
SIZE = 960            # cells across the map: 48 m
KEY_MOVE, KEY_TURN = 0.25, np.radians(12)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def join(a, b):
    """The pose b, given in the frame of pose a. Poses are (x, y, heading)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1],
                     wrap(a[2] + b[2])])


def between(a, b):
    """Where pose b is, seen from pose a."""
    c, s = np.cos(a[2]), np.sin(a[2])
    x, y = b[0] - a[0], b[1] - a[1]
    return np.array([c * x + s * y, -s * x + c * y, wrap(b[2] - a[2])])


def moved(points, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.column_stack((c * points[:, 0] - s * points[:, 1] + pose[0],
                            s * points[:, 0] + c * points[:, 1] + pose[1]))


def tidy(turn):
    """Find the readings that aren't bleed. Bleed is where the beam caught the edge of one thing and the wall
    behind it at once, and shows up as dots hanging in between."""
    a = np.asarray(turn, float).reshape(-1, 2)
    if len(a) < 10:
        return np.ones(len(a), bool)
    d, t = a[:, 1] / 1000, np.radians(a[:, 0])
    keep = np.zeros(len(a), bool)
    slanted = np.zeros(len(a), bool)
    for way in (1, -1):
        d2, gap = np.roll(d, -way), np.abs(wrap(np.roll(t, -way) - t))
        apart = np.sqrt(np.maximum(d * d + d2 * d2 - 2 * d * d2 * np.cos(gap), 0))
        near = gap < np.radians(2.5)
        keep |= near & (apart < 0.05 + 0.05 * d)           # has a neighbor on a surface
        # A surface seen almost edge-on is far more often bleed than a real wall.
        lean = np.degrees(np.arctan2(d2 * np.sin(gap), d - d2 * np.cos(gap)))
        slanted |= near & (apart > 0.06) & ((lean < 7) | (lean > 173))
    return keep & ~slanted


def heading(points):
    """Which way the walls run in one turn: (angle from 0 to 90 degrees, how sure).

    points must be in the order they were measured.
    """
    step = points[4:] - points[:-4]
    middle = points[2:-2] - (points[4:] + points[:-4]) / 2
    size = np.hypot(*step.T)
    ok = (size > 0.06) & (size < 0.6) & (np.hypot(*middle.T) < 0.12 * size)
    if ok.sum() < 25:
        return 0.0, 0.0
    angle = np.degrees(np.arctan2(step[ok, 1], step[ok, 0])) % 90
    weight = np.minimum(size[ok], 0.3)
    h = np.bincount(np.round(angle).astype(int) % 90, weight, 90)
    smooth = sum(np.roll(h, k) * w for k, w in ((-3, 1), (-2, 2), (-1, 3), (0, 4), (1, 3), (2, 2),
                                                (3, 1)))
    top = int(smooth.argmax())
    off = (angle - top + 45) % 90 - 45
    near = np.abs(off) < 5
    share = weight[near].sum() / weight.sum()
    return float(top + np.average(off[near], weights=weight[near])), float(share)


def even(points, size):
    """Keep one point per square, so that near walls don't outvote far ones."""
    if not len(points):
        return points
    cells = np.floor(points / size).astype(np.int64)
    _, first = np.unique(cells[:, 0] * 100003 + cells[:, 1], return_index=True)
    return points[np.sort(first)]


class Grid:
    """A map of how likely each cell is to hold a wall, smooth enough to climb."""

    def __init__(self, center=(0.0, 0.0), size=SIZE):
        self.size = size
        self.low = np.floor(np.asarray(center, float) / CELL) * CELL - size * CELL / 2
        self.hits = np.zeros((size, size), np.float32)
        self.field = np.zeros((size, size), np.float32)

    def add(self, points, weight=1.0):
        ij = ((points - self.low) / CELL).astype(int)
        ij = ij[((ij > 6) & (ij < self.size - 7)).all(axis=1)]
        if not len(ij):
            return
        ij = np.unique(ij, axis=0)
        self.hits[ij[:, 0], ij[:, 1]] = np.minimum(self.hits[ij[:, 0], ij[:, 1]] + weight, 6)
        (a, b), (c, d) = ij.min(axis=0) - 6, ij.max(axis=0) + 7
        near = self.hits[a:c, b:d]
        patch = np.where(near > 0, np.minimum(near + 2, 4) / 4, 0)
        for _ in range(3):
            patch = np.pad(patch, 1)
            patch = (patch[:-2, 1:-1] + 2 * patch[1:-1, 1:-1] + patch[2:, 1:-1]) / 4
            patch = np.pad(patch, ((0, 0), (1, 1)))
            patch = (patch[:, :-2] + 2 * patch[:, 1:-1] + patch[:, 2:]) / 4
        # A thin wall fades to a third when blurred. This brings it back up.
        self.field[a + 3:c - 3, b + 3:d - 3] = np.tanh(patch[3:-3, 3:-3] * 4)

    def look(self, points):
        """The field's value and slope at each point."""
        q = (points - self.low) / CELL - 0.5
        i = np.clip(np.floor(q).astype(int), 0, self.size - 2)
        u, v = np.clip(q - i, 0, 1).T
        f, x, y = self.field, i[:, 0], i[:, 1]
        a, b, c, d = f[x, y], f[x + 1, y], f[x, y + 1], f[x + 1, y + 1]
        return (a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v,
                np.column_stack(((b - a) * (1 - v) + (d - c) * v,
                                 (c - a) * (1 - u) + (d - b) * u)) / CELL)

    def score(self, points, pose):
        return float(self.look(moved(points, pose))[0].mean())

    def search(self, points, guess, reach, turn, step=0.1, turn_step=np.radians(2)):
        """Try every pose around a guess and return the best (score, pose)."""
        sample = points[::max(1, len(points) // 130)]
        shifts = np.arange(-reach, reach + step / 2, step)
        sx, sy = (g.ravel() for g in np.meshgrid(shifts, shifts, indexing="ij"))
        best = (-1.0, np.asarray(guess, float))
        far = 1 + (sx ** 2 + sy ** 2) / (4 * reach * reach)
        for t in np.arange(-turn, turn + turn_step / 2, turn_step):
            p = moved(sample, (guess[0], guess[1], guess[2] + t))
            ij = ((p[:, None, :] + np.stack((sx, sy), 1)[None] - self.low) / CELL).astype(int)
            np.clip(ij, 0, self.size - 1, out=ij)
            s = self.field[ij[..., 0], ij[..., 1]].mean(axis=0) / far
            k = int(s.argmax())
            if s[k] > best[0]:
                best = (float(s[k]), np.array([guess[0] + sx[k], guess[1] + sy[k],
                                               wrap(guess[2] + t)]))
        return best

    def climb(self, points, pose, rounds=12):
        """Slide a pose uphill to where the points sit best on the walls."""
        pose = np.array(pose, float)
        value = self.score(points, pose)
        damp = 1e-2
        for _ in range(rounds):
            c, s = np.cos(pose[2]), np.sin(pose[2])
            v, slope = self.look(moved(points, pose))
            spin = np.column_stack((-s * points[:, 0] - c * points[:, 1],
                                    c * points[:, 0] - s * points[:, 1]))
            J = np.column_stack((slope, (slope * spin).sum(axis=1)))
            H = J.T @ J
            step = np.linalg.solve(H + damp * np.diag(np.diag(H) + 1e-6), J.T @ (1 - v))
            step = np.clip(step, -0.1, 0.1)
            tried = pose + step
            new = self.score(points, tried)
            if new > value:
                pose, damp = tried, damp * 0.3
                if new - value < 1e-5:
                    break
                value = new
            else:
                damp *= 8
                if damp > 1e4:
                    break
        pose[2] = wrap(pose[2])
        return value, pose


class Walker:
    def __init__(self):
        self.grid = Grid()
        self.keys = []         # [(pose, points), ...] at spots along the path
        self.square = []       # [(wall angle seen from the lidar, how sure), ...] per spot
        self.links = []        # [(i, j, pose of j seen from i, weight), ...]
        self.path = []         # every pose
        self.speed = np.zeros(3)
        self.pose = np.zeros(3)
        self.lost = 0          # turns in a row that didn't match
        self.loops = 0
        self.last_loop = -99
        self.shown = np.zeros((SIZE, SIZE), np.uint8)   # clean readings, for the live map
        self.real = None       # cells that hold something solid, once the walk is over
        self.version = 0
        self.far = 0.0         # distance walked

    def _points(self, turn, seconds):
        """Flatten one turn, allowing for movement while it was being measured."""
        a = np.asarray(turn, float).reshape(-1, 2)
        a = a[np.argsort(a[:, 0])]
        good = tidy(a) & (a[:, 1] > 350)        # and not the person carrying it
        ok = (a[:, 1] > 150) & (a[:, 1] < 11500)
        a, good = a[ok], good[ok]
        t = np.radians(a[:, 0])
        p = np.column_stack((a[:, 1] * np.cos(t), -a[:, 1] * np.sin(t))) / 1000
        part = (a[:, 0] / 360 - 1) * seconds   # the turn ends now
        vx, vy, spin = self.speed
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        local = c * vx + s * vy, -s * vx + c * vy
        q = spin * part
        return np.column_stack((p[:, 0] * np.cos(q) - p[:, 1] * np.sin(q) + local[0] * part,
                                p[:, 0] * np.sin(q) + p[:, 1] * np.cos(q) + local[1] * part)), good

    def add(self, turn, seconds=0.1):
        """Take in one lidar turn. Returns True if its position is known."""
        seconds = min(max(seconds, 0.05), 0.5)
        ordered, good = self._points(turn, seconds)
        points = even(ordered, 0.04)
        clean = ordered[good]
        if len(points) < 40:
            self.lost += 1
            return False
        if not self.keys:
            self.grid.add(points, 3)
            self._keep(points, clean)
            self.path.append(self.pose.copy())
            return True
        guess = self.pose + self.speed * seconds
        score, pose = self.grid.climb(points, guess)
        if score < 0.62:
            wide = min(1.0, 0.3 + 0.15 * self.lost)
            turn_reach = np.radians(min(60, 16 + 8 * self.lost))
            found, start = self.grid.search(points, guess, wide, turn_reach)
            again, other = self.grid.climb(points, start)
            if again > score:
                score, pose = again, other
        step = pose - self.pose
        if np.hypot(step[0], step[1]) > 0.35 + 0.3 * self.lost:
            # Nobody walks that fast. In a hallway, a turn can match well further along.
            again, near = self.grid.climb(points, self.pose)
            step = near - self.pose
            if np.hypot(step[0], step[1]) > 0.35 + 0.3 * self.lost:
                again = 0.0
            score, pose = again, near
        if score < 0.33:
            self.lost += 1
            self.speed *= 0.5
            return False
        self.lost = 0
        step = pose - self.pose
        step[2] = wrap(step[2])
        self.speed = 0.4 * self.speed + 0.6 * step / seconds
        self.far += float(np.hypot(step[0], step[1]))
        self.pose = pose
        self.path.append(pose.copy())
        gone = between(self.keys[-1][0], pose)
        if np.hypot(gone[0], gone[1]) > KEY_MOVE or abs(gone[2]) > KEY_TURN:
            self.grid.add(moved(points, pose))
            self.links.append((len(self.keys) - 1, len(self.keys), gone, 1.0))
            self._keep(points, clean)
            self._close_loop()
        elif len(self.path) < 15:
            self.grid.add(moved(points, pose))
        self.version += 1
        return True

    def _keep(self, points, clean):
        """Remember this spot. All points are for matching; the clean ones are for drawing."""
        self.keys.append([self.pose.copy(), points, len(self.path), clean])
        self._show(clean, self.pose)
        self.square.append(heading(clean) if len(clean) > 30 else (0.0, 0.0))

    def _show(self, clean, pose):
        ij = ((moved(clean, pose) - self.grid.low) / CELL).astype(int)
        ij = np.unique(ij[((ij >= 0) & (ij < SIZE)).all(axis=1)], axis=0)
        self.shown[ij[:, 0], ij[:, 1]] = np.minimum(self.shown[ij[:, 0], ij[:, 1]], 200) + 1

    def _close_loop(self):
        """Look for an old spot nearby and, if it matches, pull the path together."""
        now = len(self.keys) - 1
        if now % 40 == 0:
            self._relax()        # keeps the walls square, even before the path meets itself
        if now < 25 or now - self.last_loop < 6:
            return
        pose, points = self.keys[now][:2]
        places = np.array([k[0][:2] for k in self.keys])
        near = np.hypot(*(places - pose[:2]).T)
        walked = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(places, axis=0).T))))
        old = np.flatnonzero((near < 3.0) & (walked[now] - walked > 8.0))
        if not len(old):
            return
        middle = int(old[near[old].argmin()])
        group = [k for k in range(max(0, middle - 8), min(now - 20, middle + 9))]
        local = Grid(self.keys[middle][0][:2], 480)
        for k in group:
            local.add(moved(self.keys[k][1], self.keys[k][0]), 1.5)
        _, start = local.search(points, pose, 1.0, np.radians(14), 0.1)
        score, found = local.climb(points, start)
        self.last_loop = now
        if score < 0.62:
            return
        self.links.append((middle, now, between(self.keys[middle][0], found), 4.0))
        off = between(pose, found)
        self.loops += 1
        if np.hypot(off[0], off[1]) > 0.04 or abs(off[2]) > np.radians(0.6):
            self._relax()

    def _grain(self):
        """The direction that most walls run in, over the whole map, from 0 to 90."""
        angle = np.array([(np.degrees(k[0][2]) + a) % 90 for k, (a, _) in
                          zip(self.keys, self.square)])
        sure = np.array([s if s > 0.45 else 0.0 for _, s in self.square])
        if (sure > 0).sum() < 8:
            return None
        h = np.bincount(np.round(angle).astype(int) % 90, sure, 90)
        h = sum(np.roll(h, k) for k in range(-3, 4))
        off = (angle - h.argmax() + 45) % 90 - 45
        near = (np.abs(off) < 6) & (sure > 0)
        # Without a clear favorite, leave the headings alone.
        if sure[near].sum() < 0.4 * sure.sum():
            return None
        return float(h.argmax() + np.average(off[near], weights=sure[near]))

    def _relax(self):
        """Adjust every pose so that all links between them agree best."""
        grain = self._grain()
        before = [k[0].copy() for k in self.keys]
        x = np.array(before)
        n = len(x)
        for _ in range(6):
            H, g = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
            for i, j, seen, weight in self.links:
                c, s = np.cos(x[i, 2]), np.sin(x[i, 2])
                dx, dy = x[j, :2] - x[i, :2]
                e = between(x[i], x[j]) - seen
                e[2] = wrap(e[2])
                A = np.array([[-c, -s, -s * dx + c * dy], [s, -c, -c * dx - s * dy],
                              [0, 0, -1.0]])
                B = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
                W = np.diag([400.0, 400.0, 3000.0]) * weight
                a, b = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
                H[a, a] += A.T @ W @ A
                H[a, b] += A.T @ W @ B
                H[b, a] += B.T @ W @ A
                H[b, b] += B.T @ W @ B
                g[a] += A.T @ W @ e
                g[b] += B.T @ W @ e
            if grain is not None:
                # Most walls in a building run in two directions. Pull each spot's heading
                # so that its walls do too, unless they clearly run some other way.
                for k, (angle, sure) in enumerate(self.square):
                    if sure > 0.45:
                        e = (np.degrees(x[k, 2]) + angle - grain + 45) % 90 - 45
                        if abs(e) < 14:
                            pull = 900.0 * sure * (1.0 if abs(e) < 8 else 0.4)
                            H[3 * k + 2, 3 * k + 2] += pull
                            g[3 * k + 2] += pull * np.radians(e)
            H[:2, :2] += np.eye(2) * 1e9
            if grain is None:
                H[2, 2] += 1e9
            step = np.linalg.solve(H, -g).reshape(-1, 3)
            x += step
            if abs(step).max() < 1e-4:
                break
        for k, new in zip(self.keys, x):
            k[0] = new
            k[0][2] = wrap(new[2])
        # Carry the rest of the path along with the spots it belongs to.
        marks = [k[2] for k in self.keys]
        for k, (old, key) in enumerate(zip(before, self.keys)):
            end = marks[k + 1] if k + 1 < n else len(self.path)
            for m in range(marks[k], end):
                self.path[m] = join(key[0], between(old, self.path[m]))
        self.pose = join(self.keys[-1][0], between(before[-1], self.pose))
        self.rebuild()

    def rebuild(self):
        self.grid = Grid()
        self.shown[:] = 0
        for pose, points, _, clean in self.keys:
            self.grid.add(moved(points, pose))
            self._show(clean, pose)
        self.version += 1

    def finish(self):
        """Tidy up: link spots that saw the same walls, then sharpen the whole map."""
        for reach in (0.6, 0.35, 0.2):
            self._link_neighbors(reach)
            self._relax()
        for _ in range(3):
            for k in self.keys:
                score, pose = self.grid.climb(k[1], k[0], 6)
                off = between(k[0], pose)
                if score > 0.5 and np.hypot(off[0], off[1]) < 0.12 and abs(off[2]) < 0.05:
                    k[0] = pose
            self.rebuild()
        self._square()
        self._carve()

    def _link_neighbors(self, reach):
        """Match every spot against the spots near it that were visited at other times."""
        self.links = [k for k in self.links if k[1] - k[0] == 1]
        places = np.array([k[0][:2] for k in self.keys])
        n = len(self.keys)
        for now in range(0, n, 1 if n < 300 else 2):
            near = np.hypot(*(places - places[now]).T)
            old = np.flatnonzero((near < 3.0) & (np.arange(n) < now - 15))
            if len(old) < 3:
                continue
            old = old[np.argsort(near[old])[:14]]
            middle = int(old[0])
            local = Grid(places[middle], 400)
            for k in old:
                local.add(moved(self.keys[k][1], self.keys[k][0]), 1.5)
            points, pose = self.keys[now][1], self.keys[now][0]
            score, found = local.climb(points, pose)
            if score < 0.55 and reach > 0.3:
                _, start = local.search(points, pose, reach, np.radians(10))
                score, found = local.climb(points, start)
            off = between(pose, found)
            if score > 0.55 and np.hypot(off[0], off[1]) < reach + 0.2:
                self.links.append((middle, now, between(self.keys[middle][0], found),
                                   2.0 * score))

    def _square(self):
        """Turn the map so that most walls run straight across or straight up."""
        points = np.concatenate([moved(p, pose) for pose, p, *_ in self.keys])
        points = points[::max(1, len(points) // 30000)]

        def sharp(angle):
            q = moved(points, (0, 0, angle))
            return sum((np.bincount(((v - v.min()) / 0.04).astype(int)) ** 2.0).sum()
                       for v in q.T)
        angle = max(np.radians(np.arange(-45, 45, 1.0)), key=sharp)
        angle = max(angle + np.radians(np.arange(-1, 1.01, 0.1)), key=sharp)
        turn = np.array([0, 0, angle])
        for k in self.keys:
            k[0] = join(turn, k[0])
        self.path = [join(turn, p) for p in self.path]
        self.pose = join(turn, self.pose)
        self.rebuild()

    def _carve(self):
        """Keep only what stayed put: erase cells that other beams passed straight through.

        That removes the person carrying the lidar, people walking by and bleed.
        """
        size = self.grid.size
        hits, past = np.zeros(size * size), np.zeros(size * size)

        def cells(p):
            ij = ((p - self.grid.low) / CELL).astype(int)
            ok = ((ij >= 0) & (ij < size)).all(axis=1)
            return ij[ok, 0] * size + ij[ok, 1]
        for pose, _, _, clean in self.keys:
            if not len(clean):
                continue
            hits[np.unique(cells(moved(clean, pose)))] += 1
            far = np.hypot(*clean.T)
            steps = np.arange(0.25, min(far.max(), 14.0), CELL * 0.8)
            # Stop short of what each beam hit, more so far away where aim matters more.
            on = steps[None] < (far - 0.12 - 0.02 * far)[:, None]
            ray, step = np.nonzero(on)
            passed = clean[ray] * (steps[step] / far[ray])[:, None]
            past[np.unique(cells(moved(passed, pose)))] += 1
        hits, past = hits.reshape(size, size), past.reshape(size, size)
        # A wall seen from both sides can be a cell off, so count its neighbors as hits too.
        near = sum(np.roll(hits, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))
        solid = (hits >= 1) & (near >= 3) & (past < 0.8 * near)
        company = sum(np.roll(solid, (a, b), (0, 1)).astype(int)
                      for a in (-1, 0, 1) for b in (-1, 0, 1))
        self.real = solid & (company >= 3)
        self.past = past

    def walls(self):
        """The map as points: cells that hold something."""
        i, j = np.nonzero(self.shown >= 2 if self.real is None else self.real)
        return np.column_stack((i, j)) * CELL + self.grid.low + CELL / 2

    def open_floor(self):
        """Where beams passed, as rows of (x, y, how many turns saw it), in 10 cm squares."""
        if self.real is None:
            return np.empty((0, 3))
        half = self.grid.size // 2
        p = self.past.reshape(half, 2, half, 2).max(axis=(1, 3))
        i, j = np.nonzero(p >= 2)
        return np.column_stack((np.column_stack((i, j)) * 2 * CELL + self.grid.low + CELL,
                                p[i, j]))

    def scans(self, most=40):
        """The turns seen from well-spread spots: [(points, (x, y)), ...]."""
        spots = np.array([k[0][:2] for k in self.keys])
        chosen, gap = [0], np.hypot(*(spots - spots[0]).T)
        while len(chosen) < min(most, len(spots)) and gap.max() > 0.5:
            k = int(gap.argmax())
            chosen.append(k)
            gap = np.minimum(gap, np.hypot(*(spots - spots[k]).T))
        out = []
        for k in chosen:
            p = moved(self.keys[k][3], self.keys[k][0])
            if self.real is not None and len(p):
                ij = np.clip(((p - self.grid.low) / CELL).astype(int), 0, self.grid.size - 1)
                p = p[self.real[ij[:, 0], ij[:, 1]]]
            out.append((p, tuple(float(v) for v in self.keys[k][0][:2])))
        return out
