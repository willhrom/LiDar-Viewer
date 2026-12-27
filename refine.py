"""Works out how the lidar really sat on its stand, using the room itself as the ruler.

A lidar that leans a degree on its mount, or sits a little off the turning axis, bends
every flat surface by centimetres. Real ceilings are level and real walls are flat and
upright, so the mount, the range bias and the turning angles are adjusted together until
the surfaces that the scan found come out that way.
"""
import numpy as np

import cloud
import progress
import room
import spin

# roll and lean of the mount in degrees, the two offsets in metres, how far every range
# reads long in metres, and the two ways the turning axis can lean, in degrees.
NAMES = ("roll", "lean", "axis", "side", "long", "tip_x", "tip_y")
MOST = 900           # slices to solve for at once. Longer scans are filled in between.
EXPECT = np.array([3.0, 3.0, 0.05, 0.05, 0.003, 3.0, 3.0])     # typical size of each. The C1 reads true to 3 mm.


def place(fix, turn, angle, far):
    """Points for readings, with x, y level and z up. turn: the stand's angle, degrees."""
    roll, lean, axis, side, long, tip_x, tip_y = fix
    a, t = np.radians(angle + roll), np.radians(turn)
    d = far - long
    across, up = d * np.sin(a) + side, d * np.cos(a)
    b = np.radians(lean)
    out, up = axis + up * np.sin(b), up * np.cos(b)      # the scan plane leans outward
    x = out * np.cos(t) - across * np.sin(t)
    y = out * np.sin(t) + across * np.cos(t)
    p, q = np.radians(tip_x), np.radians(tip_y)
    return np.column_stack((x + up * q, y - up * p, up - x * q + y * p))


def _readings(slices, least=0.25):
    rows = []
    for k, (turn, points) in enumerate(slices):
        a = np.asarray(points, float).reshape(-1, 2)
        t = np.broadcast_to(np.asarray(turn, float), len(a))
        ok = a[:, 1] > least * 1000
        rows.append(np.column_stack((np.full(ok.sum(), k), t[ok], a[ok, 0], a[ok, 1] / 1000)))
    return np.concatenate(rows)


def _surfaces(points):
    """The ceiling, the floor and the walls: [(kind, heading or 0, distance), ...]."""
    floor, ceiling = room.levels(points)
    made = room.find_walls([(points, np.zeros(2))], ceiling)
    found = [("flat", 0.0, ceiling), ("flat", 0.0, floor)]
    for x1, y1, x2, y2 in made:
        size = np.hypot(x2 - x1, y2 - y1)
        if size > 0.8:
            h = np.arctan2(x2 - x1, -(y2 - y1))
            found.append(("wall", float(h), float(x1 * np.cos(h) + y1 * np.sin(h)),
                          (x1, y1, x2, y2)))
    return found, made


def _choose(points, surfaces, gate):
    """Which surface each reading lies on, or -1."""
    best, which = np.full(len(points), gate), np.full(len(points), -1)
    low, high = min(s[2] for s in surfaces[:2]), max(s[2] for s in surfaces[:2])
    for k, s in enumerate(surfaces):
        if s[0] == "flat":
            off = np.abs(points[:, 2] - s[2])
        else:
            off = np.abs(points[:, 0] * np.cos(s[1]) + points[:, 1] * np.sin(s[1]) - s[2])
            along = -points[:, 0] * np.sin(s[1]) + points[:, 1] * np.cos(s[1])
            x1, y1, x2, y2 = s[3]
            ends = sorted((-x * np.sin(s[1]) + y * np.cos(s[1])) for x, y in ((x1, y1), (x2, y2)))
            off = np.where((along > ends[0] + 0.05) & (along < ends[1] - 0.05)
                           & (points[:, 2] > low + 0.12) & (points[:, 2] < high - 0.12), off, 9)
        near = off < best
        best[near], which[near] = off[near], k
    return which


def solve(slices, fix, knots=0, stiff=0.6, rounds=(0.15, 0.10, 0.07, 0.05, 0.04, 0.04)):
    """Improve a mount. Returns (fix, how much to add to each slice's angle, before, after).

    fix: a first guess, in the order of NAMES. knots: how many places along the scan where
    the turning angle may be off, by about stiff degrees from one to the next.
    """
    data = _readings(slices)
    if len(data) > 60000:
        data = data[np.sort(np.random.default_rng(0).permutation(len(data))[:60000])]
    k, turn, angle, far = data.T
    fix, n = np.array(fix, float), len(slices)
    first = np.array(fix)
    spots = np.linspace(0, n - 1, knots) if knots else np.zeros(0)
    bend = np.zeros(knots)

    def points(fix, bend):
        return place(fix, turn + (np.interp(k, spots, bend) if knots else 0), angle, far)

    before = after = None
    for gate in progress.steps(rounds):
        p = points(fix, bend)
        surfaces, _ = _surfaces(p)
        for _ in range(4):
            p = points(fix, bend)
            which = _choose(p, surfaces, gate)
            on = which >= 0
            used = [s for s in range(len(surfaces)) if (which == s).sum() > 150]
            on &= np.isin(which, used)
            if len(used) < 3 or on.sum() < 2000:
                return None
            # Big and close surfaces have far more readings. Even that out.
            count = np.bincount(which[on], minlength=len(surfaces))
            weight = 1 / np.sqrt(np.maximum(count, 1))[which[on]]
            weight *= 1 / weight.mean()

            def off(p):
                r = np.zeros(on.sum())
                w = which[on]
                for s in used:
                    m = w == s
                    q = p[m]
                    r[m] = q[:, 2] - surfaces[s][2] if surfaces[s][0] == "flat" else \
                        q[:, 0] * np.cos(surfaces[s][1]) + q[:, 1] * np.sin(surfaces[s][1]) \
                        - surfaces[s][2]
                return r
            kk, tt, aa, ff = k[on], turn[on], angle[on], far[on]
            hats = np.stack([np.interp(kk, spots, np.eye(knots)[i]) for i in range(knots)], 1) \
                if knots else np.zeros((on.sum(), 0))
            now = tt + hats @ bend
            r = off(place(fix, now, aa, ff))
            columns = []
            for i in range(len(fix)):
                more = np.array(fix)
                e = 0.05 if i in (0, 1, 5, 6) else 0.001
                more[i] += e
                columns.append((off(place(more, now, aa, ff)) - r) / e)
            swing = (off(place(fix, now + 0.05, aa, ff)) - r) / 0.05
            here = p[on]
            for s in used:                          # the surfaces can move too
                m = which[on] == s
                columns.append(np.where(m, -1.0, 0.0))
                if surfaces[s][0] == "wall":
                    h = surfaces[s][1]
                    columns.append(np.where(m, -here[:, 0] * np.sin(h) + here[:, 1] * np.cos(h), 0))
            J = np.column_stack(columns + [hats * swing[:, None]])
            w = weight / (1 + (r / 0.012) ** 2) / 0.008 ** 2 / 12   # neighbors aren't independent
            H, g = (J.T * w) @ J, (J.T * w) @ r
            m = len(fix)
            H[np.arange(m), np.arange(m)] += 1 / EXPECT ** 2
            g[:m] += (fix - first) / EXPECT ** 2
            if knots:
                a = len(H) - knots
                D = np.diff(np.eye(knots), axis=0) / stiff
                H[a:, a:] += D.T @ D + np.ones((knots, knots)) * 100
                g[a:] += D.T @ (D @ bend) + 100 * bend.sum()
            step = np.linalg.solve(H + np.eye(len(H)) * 1e-6, -g)
            fix = fix + step[:m]
            if knots:
                bend = bend + step[-knots:]
            i = m
            for s in used:
                old = list(surfaces[s])
                old[2] += step[i]
                i += 1
                if old[0] == "wall":
                    old[1] += step[i]
                    i += 1
                surfaces[s] = tuple(old)
            size = float(np.sqrt(np.average(np.minimum(np.abs(r), 0.05) ** 2, weights=weight)))
            if before is None:
                before = size
            after = size
    shift = np.interp(np.arange(n), spots, bend) if knots else np.zeros(n)
    return fix, shift, before, after


def rebuild(slices, fix, shift, least=0.15):
    """Every reading of a scan as points. shift: degrees per slice, or its whole motion."""
    if np.ndim(shift) == 2:
        import laps
        return laps.rebuild(slices, fix, shift, least)
    out = [np.empty((0, 3))]
    for (turn, points), more in zip(slices, shift):
        a = np.asarray(points, float).reshape(-1, 2)
        ok = a[:, 1] >= least * 1000
        t = np.broadcast_to(np.asarray(turn, float), len(a))[ok] + more
        out.append(place(fix, t, a[ok, 0], a[ok, 1] / 1000))
    return np.concatenate(out)


def _patches(points, group, groups, size):
    """Flat patches in cubes of the room, as seen by all passes but one.

    Returns (function giving the cube of points, middles, normals, usable), the last three
    with one row per pass that was left out.
    """
    low = points.min(axis=0) - size
    shape = np.ceil((points.max(axis=0) - low) / size).astype(int) + 1

    def cube(p):
        i = np.clip(np.floor((p - low) / size).astype(int), 0, shape - 1)
        return (i[:, 0] * shape[1] + i[:, 1]) * shape[2] + i[:, 2]
    total = int(np.prod(shape))
    key = cube(points) + total * group
    local = points - points.mean(axis=0)
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    n = np.bincount(key, minlength=total * groups).reshape(groups, -1).astype(float)
    m = np.stack([np.bincount(key, local[:, a], total * groups).reshape(groups, -1)
                  for a in range(3)], 2)
    q = np.stack([np.bincount(key, local[:, a] * local[:, b], total * groups).reshape(groups, -1)
                  for a, b in pairs], 2)
    out = []
    for g in range(groups):
        N, M, Q = n.sum(0) - n[g], m.sum(0) - m[g], q.sum(0) - q[g]
        use = np.flatnonzero(N >= 6)
        mean = M[use] / N[use, None]
        C = np.empty((len(use), 3, 3))
        for c, (a, b) in enumerate(pairs):
            C[:, a, b] = C[:, b, a] = Q[use, c] / N[use] - mean[:, a] * mean[:, b]
        value, vector = np.linalg.eigh(C)
        flat = (value[:, 0] < 0.018 ** 2) & (value[:, 1] > (0.13 * size) ** 2) \
            & (value[:, 0] < 0.15 * value[:, 1])
        middle, normal, ok = np.zeros((total, 3)), np.zeros((total, 3)), np.zeros(total, bool)
        middle[use], normal[use], ok[use] = mean + points.mean(axis=0), vector[:, :, 0], flat
        out.append((middle, normal, ok))
    return cube, out


def _direction(p, group):
    """The way that most of the walls run, in radians, 0 to a quarter turn."""
    _, ways, _, count = _upright(p, group, 0.45, 0.0, np.pi)
    a = np.arctan2(ways[:, 1], ways[:, 0]) % (np.pi / 2)
    tries = np.radians(np.arange(0, 90, 0.5))
    gap = (a[:, None] - tries + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(tries[(np.minimum(count, 200)[:, None] * np.exp(-(gap / 0.07) ** 2)).sum(0).argmax()])


def _upright(p, group, size, square, allow):
    """Bits of wall that should run squarely: (which bit each point is on or -1, normals).

    square: the room's own direction in radians. allow: how far off square, in radians, a
    bit of wall may be now and still be taken for a square one.
    """
    z = p[:, 2]
    h, edges = np.histogram(z[z > 0.3], np.arange(0.3, 6, 0.02))
    top = edges[h.argmax()]
    mid = np.flatnonzero((z < top - 0.12) & (z > top - 1.9))
    cell = np.floor(p[mid, :2] / size).astype(np.int64) + 5000
    _, which, count = np.unique((cell[:, 0] * 10000 + cell[:, 1]) * 50 + group[mid],
                                return_inverse=True, return_counts=True)
    q = p[mid]
    total = [np.bincount(which, v) / count for v in
             (q[:, 0], q[:, 1], z[mid], q[:, 0] ** 2, q[:, 1] ** 2, q[:, 0] * q[:, 1], z[mid] ** 2)]
    x, y, zz = total[:3]
    a, b, c = total[3] - x * x, total[4] - y * y, total[5] - x * y
    along = 0.5 * np.arctan2(2 * c, a - b)
    spread = np.hypot(a - b, 2 * c)
    thin, long = (a + b - spread) / 2, (a + b + spread) / 2
    off = (along - square + np.pi / 4) % (np.pi / 2) - np.pi / 4
    ok = (count > 14) & (total[6] - zz ** 2 > 0.15 ** 2) & (thin < 0.12 * long) \
        & (long > (0.12 * size) ** 2) & (np.abs(off) < allow)
    way = along - off + np.pi / 2
    number = np.where(ok, np.cumsum(ok) - 1, -1)
    label = np.full(len(p), -1)
    label[mid] = number[which]
    return label, np.column_stack((np.cos(way), np.sin(way), 0 * way))[ok], off[ok], count[ok]


def follow(slices, fix, shift, jerk=0.05, square=True, rounds=(0.25, 0.25, 0.2, 0.2, 0.16, 0.16, 0.12, 0.12,
                                                 0.12, 0.10, 0.10, 0.10)):
    """Give every slice of a hand-turned scan its own angle.

    A hand speeds up and slows down from one moment to the next. After half a circle the
    lidar sees everything again, so each pass is laid onto what the other passes saw, and
    onto the big flat surfaces. jerk: how much the speed may change per slice, in degrees.
    Returns (fix, shift).
    """
    if len(slices) > MOST:
        some = _thinned(len(slices))
        fix, part = follow([slices[i] for i in some], fix, np.asarray(shift)[some], jerk, square, rounds)
        return fix, np.interp(np.arange(len(slices)), some, part)
    data = _readings(slices)
    if len(data) > 90000:
        data = data[np.sort(np.random.default_rng(0).permutation(len(data))[:90000])]
    k, turn, angle, far = data.T
    k = k.astype(int)
    n, fix, shift = len(slices), np.array(fix, float), np.array(shift, float)
    first, facing, turns = fix.copy(), None, 0
    D = np.diff(np.eye(n), 2, axis=0)
    base = np.array([float(np.mean(t)) for t, _ in slices])
    for size in progress.steps(rounds):
        for _ in range(2):
            now = turn + shift[k]
            p = place(fix, now, angle, far)
            whole = base + shift
            group = np.floor((whole[k] - whole.min()) / 180).astype(int)
            groups = int(group.max()) + 1
            if groups < 2:
                return fix, shift
            cube, patches = _patches(p, group, groups, size)
            keys = cube(p)
            middle, normal, ok = np.zeros_like(p), np.zeros_like(p), np.zeros(len(p), bool)
            for g in range(groups):
                m = group == g
                middle[m], normal[m], ok[m] = (part[keys[m]] for part in patches[g])
            r = ((p - middle) * normal).sum(axis=1)
            ok &= np.abs(r) < 0.6 * size
            if turns % 4 == 0:
                surfaces, _made = _surfaces(p)
            which = _choose(p, surfaces, min(0.12, size))
            for s, surface in enumerate(surfaces):
                m = which == s
                if m.sum() < 300:
                    continue
                if surface[0] == "flat":
                    way = np.array([0, 0, 1.0])
                else:
                    way = np.array([np.cos(surface[1]), np.sin(surface[1]), 0])
                    # Let the wall turn a little to fit best.
                    side = np.array([-way[1], way[0], 0])
                    along, off = p[m] @ side, p[m] @ way
                    fit = np.polyfit(along, off, 1, w=1 / (1 + ((off - np.median(off)) / 0.03) ** 2))
                    way = way - fit[0] * side
                    way /= np.linalg.norm(way)
                off = p[m] @ way
                use = m & ~ok
                normal[use] = way
                r[use] = p[use] @ way - np.median(off)
                ok |= use
            label = np.full(len(p), -1)
            if square:
                # Which way the walls run, then hold the bits that are nearly square to it.
                if facing is None:
                    facing = _direction(p, group)
                allow = np.radians(max(8, 28 - 2 * turns))
                label, ways, off, count = _upright(p, group, 0.45, facing, allow)
            turns += 1
            on = np.flatnonzero(ok)
            walls = np.flatnonzero(label >= 0)
            rows = np.concatenate((on, walls))
            if len(walls):
                middles = np.stack([np.bincount(label[walls], p[walls, a]) for a in range(3)], 1) \
                    / np.bincount(label[walls])[:, None]
                normal = np.concatenate((normal[on], ways[label[walls]]))
                r = np.concatenate((r[on], ((p[walls] - middles[label[walls]])
                                            * ways[label[walls]]).sum(axis=1)))
            else:
                normal, r = normal[on], r[on]
            kk, nn, rr = k[rows], normal, r
            args = angle[rows], far[rows]
            here = p[rows]
            ok = rows
            swing = ((place(fix, now[ok] + 0.05, *args) - here) * nn).sum(axis=1) / 0.05
            G = []
            for i in range(len(fix)):
                more = fix.copy()
                e = 0.05 if i in (0, 1, 5, 6) else 0.001
                more[i] += e
                G.append(((place(more, now[ok], *args) - here) * nn).sum(axis=1) / e)
            G = np.column_stack(G)
            loose = np.where(np.arange(len(rr)) < len(on), 0.015, 0.03 if turns > 8 else 0.08)
            w = 1 / (1 + (rr / loose) ** 2) ** 2 / 0.01 ** 2 / 6
            m = len(fix)
            H = np.zeros((m + n, m + n))
            H[:m, :m] = (G.T * w) @ G + np.diag(1 / EXPECT ** 2)
            cross = np.stack([np.bincount(kk, w * swing * G[:, i], n) for i in range(m)])
            H[:m, m:], H[m:, :m] = cross, cross.T
            H[m:, m:] = np.diag(np.bincount(kk, w * swing ** 2, n)) + D.T @ D / jerk ** 2 + 0.01
            g = np.concatenate(((G.T * w) @ rr + (fix - first) / EXPECT ** 2,
                                np.bincount(kk, w * swing * rr, n)
                                + D.T @ (D @ whole) / jerk ** 2 + 0.01 * shift.sum()))
            back = np.diff(whole) - 0.03
            b = np.where(back < 0, 1 / 0.05 ** 2, 0)
            T = np.diff(np.eye(n), axis=0)
            H[m:, m:] += (T.T * b) @ T
            g[m:] += T.T @ (b * back)
            if len(walls):                 # each bit of wall may move, but not turn
                bit, ww = label[walls], w[len(on):]
                c = -ww
                size_ = len(ways)
                E = np.zeros((m + n, size_))
                E[:m] = np.stack([np.bincount(bit, c * G[len(on):, i], size_) for i in range(m)])
                np.add.at(E, (m + kk[len(on):], bit), c * swing[len(on):])
                own = np.bincount(bit, ww, size_) + 1.0
                pull = np.bincount(bit, c * rr[len(on):], size_)
                H -= (E / own) @ E.T
                g -= E @ (pull / own)
            step = np.linalg.solve(H + np.eye(m + n) * 1e-6, -g)
            fix, shift = fix + step[:m], shift + step[m:]
    return fix, shift


def _outline(p, k):
    """The wall that each slice saw on either side: rows of (slice, side, distance, bearing)."""
    z = p[:, 2]
    h, edges = np.histogram(z[z > 0.3], np.arange(0.3, 6, 0.02))
    top = edges[h.argmax()]
    m = np.flatnonzero((z < top - 0.15) & (z > top - 1.3))
    far, bearing = np.hypot(p[m, 0], p[m, 1]), np.arctan2(p[m, 1], p[m, 0])
    rows = []
    for one in np.split(np.arange(len(m)), np.flatnonzero(np.diff(k[m])) + 1):
        if len(one) < 3:
            continue
        lead = bearing[one[0]]
        same = np.cos(bearing[one] - lead) > 0
        for side in (same, ~same):
            i = one[side]
            if len(i) >= 3:
                reach = np.sort(far[i])[int(0.8 * (len(i) - 1))]
                j = i[np.abs(far[i] - reach) < 0.05]
                b = bearing[j[0]]
                rows.append((k[m[i[0]]], reach, b + np.mean(np.angle(np.exp(1j * (bearing[j] - b))))))
    return np.array(rows)


def _label(off):
    """Follow a stretch of wall and say which way it runs: 0 or 1, or 2 for neither.

    off: how far each spot is from running each way, in degrees, one column per way.
    Turning a corner has a price, so a short slanted bit stays with the wall it is part of.
    """
    cost = np.column_stack((np.minimum((off / 14.0) ** 2, 2.2), np.full(len(off), 1.7)))
    price = np.array([[0, 5.0, 4.0], [5.0, 0, 4.0], [4.0, 4.0, 0]])
    best, came = cost[0], []
    for row in cost[1:]:
        options = best[:, None] + price
        came.append(options.argmin(axis=0))
        best = options.min(axis=0) + row
    out = [int(best.argmin())]
    for c in reversed(came):
        out.append(int(c[out[-1]]))
    return np.array(out[::-1])


def _thinned(n):
    return np.unique(np.round(np.linspace(0, n - 1, MOST)).astype(int))


def crispness(points):
    """How sharp a scan is: (cubes that hold a reading, how much wall is in straight lines).

    The same readings fill fewer cubes when every pass agrees, and make taller peaks when
    the walls run straight.
    """
    cells = np.floor(points / 0.05).astype(np.int64) + 1000
    cubes = len(np.unique((cells[:, 0] * 4000 + cells[:, 1]) * 4000 + cells[:, 2]))
    z = points[:, 2]
    h, edges = np.histogram(z[z > 0.3], np.arange(0.3, 6, 0.02))
    top = edges[h.argmax()]
    flat = np.unique(np.floor(points[(z < top - 0.15) & (z > top - 1.3), :2] / 0.04), axis=0) * 0.04
    best = 0.0
    for a in np.radians(np.arange(0, 90, 0.5)):
        c, s = np.cos(a), np.sin(a)
        best = max(best, sum((np.bincount(np.floor((v + 40) / 0.05).astype(int)) ** 2.0).sum()
                             for v in (flat[:, 0] * c + flat[:, 1] * s, flat[:, 1] * c - flat[:, 0] * s)))
    return cubes, best / max(len(flat), 1) ** 2


def same_views(slices):
    """Pairs of slices that show the same view, half a circle apart: (i, j).

    Either one may linger where the hand slowed down, so one slice can match several.
    """
    p, seen = spin._profiles([(0, 0, points) for _, points in slices])
    lag, mirror, _, score = spin._find_half_turn(p, seen)
    n = len(p)
    if not lag or score > 0.75 or n - lag < 20:
        return np.empty((0, 2), int)
    order = (mirror - np.arange(p.shape[1])) % p.shape[1]
    f, fs = p[:, order], seen[:, order]
    cost = np.full((n, n), np.inf)
    low, high = max(3, int(lag * 0.5)), min(n - 1, int(lag * 1.6))
    for i in range(n - low):
        j = np.arange(i + low, min(n, i + high + 1))
        both = seen[i] * fs[j]
        cost[i, j] = (np.minimum(np.abs(p[i] - f[j]), 0.4) * both).sum(1) / np.maximum(both.sum(1), 1)
    usual = np.median(cost[np.isfinite(cost)])
    price = 0.04 * usual
    total, came = np.full((n, n), np.inf), np.zeros((n, n), np.int8)
    total[0] = cost[0]
    for step in range(low + 1, 2 * n - 1):    # i + j == step
        i = np.arange(max(1, step - n + 1), min(n - 1, (step - low) // 2) + 1)
        j = step - i
        i, j = i[j > i], j[j > i]
        if not len(i):
            continue
        options = np.stack((total[i - 1, j - 1], total[i - 1, j] + price, total[i, j - 1] + price))
        pick = options.argmin(axis=0)
        # Every slice passed adds its cost, so a slanted path isn't cheaper than a straight one.
        total[i, j] = options.min(axis=0) + cost[i, j] * np.where(pick == 0, 1.0, 0.5)
        came[i, j] = pick
    ends = np.array([[i, n - 1] for i in range(n) if np.isfinite(total[i, n - 1])])
    if not len(ends):
        return np.empty((0, 2), int)
    i, j = ends[np.argmin(total[ends[:, 0], n - 1] / (ends[:, 0] + 20))]
    path = []
    while i > 0:
        path.append((i, j))
        c = came[i, j]
        i, j = i - (c != 2), j - (c != 1)
    path = np.array(path[::-1])
    return path[cost[path[:, 0], path[:, 1]] < 0.8 * usual]


def _unstretch(now, s, rest, reach, parts=18, seed=1):
    """Undo a change of speed that comes back every half circle.

    Someone who pushes at the same place every time around speeds up at the same place
    every time, and then all passes agree on the same bent room. What gives it away is that
    the walls aren't straight. So of all the ways to stretch half a circle, this looks for
    the one that puts the most wall into the fewest straight lines, all square to each other.
    """
    start = now.min()
    phase = (now[s] - start) / np.pi
    turn, phase = np.floor(phase), phase % 1
    grid = np.linspace(0, 1, parts + 1)
    rng = np.random.default_rng(seed)
    order = np.lexsort((phase, turn, np.sin(rest) > 0))
    side = np.sin(rest[order]) > 0
    same = (np.diff(turn[order]) == 0) & (np.diff(side.astype(int)) == 0)

    def bearings(a):                            # one row per try
        slope = np.exp(a[:, :parts] - a[:, :parts].mean(axis=1, keepdims=True))
        total = np.concatenate((np.zeros((len(a), 1)), np.cumsum(slope, axis=1)), axis=1)
        total /= total[:, -1:]
        k = np.minimum((phase * parts).astype(int), parts - 1)
        f = phase * parts - k
        w = total[:, k] * (1 - f) + total[:, k + 1] * f
        return (turn + w) * np.pi + rest + a[:, parts:]

    def score(a):
        b = bearings(a)
        out = np.zeros(len(a))
        x, y = reach * np.cos(b), reach * np.sin(b)
        step = np.hypot(np.diff(x[:, order], axis=1), np.diff(y[:, order], axis=1))
        step = np.where(same & (step < 0.35), step, 0)
        size = np.zeros_like(x)
        size[:, order[:-1]] += step / 2
        size[:, order[1:]] += step / 2
        size /= np.maximum(size.sum(axis=1, keepdims=True), 1e-9)
        rows = np.arange(len(a))[:, None]
        for v in (x, y):
            q = np.clip((v + 13) / 0.05, 0, 517)
            i = q.astype(int)
            h = np.bincount((rows * 520 + i).ravel(), (size * (1 - q + i)).ravel(), len(a) * 520)
            h += np.bincount((rows * 520 + i + 1).ravel(), (size * (q - i)).ravel(), len(a) * 520)
            h = h.reshape(len(a), 520)
            h = h[:, 1:-1] * 0.5 + (h[:, 2:] + h[:, :-2]) * 0.25
            out += (h ** 2).sum(axis=1)
        ring = a[:, :parts]
        return out - 0.004 * (np.diff(np.column_stack((ring, ring[:, :1])), axis=1) ** 2).sum(axis=1) \
            - 0.003 * (ring ** 2).sum(axis=1)

    best = None
    for first in progress.steps(np.radians(np.arange(0, 90, 7.5))):          # a small evolution strategy
        mean = np.zeros(parts + 1)
        mean[-1] = first
        C, sigma = np.diag(np.r_[np.full(parts, 0.25), 0.08] ** 2), 1.0
        for generation in range(45):
            tries = rng.multivariate_normal(mean, C * sigma ** 2, 60, method="cholesky")
            value = score(tries)
            top = tries[np.argsort(-value)[:15]]
            gap = top - mean
            C = 0.75 * C + 0.25 * (gap.T @ gap / 15) / sigma ** 2 + np.eye(parts + 1) * 1e-7
            mean = top.mean(axis=0)
        value = float(score(mean[None])[0])
        if best is None or value > best[0]:
            best = value, mean, C
    _, mean, C = best
    for generation in range(120):
        tries = rng.multivariate_normal(mean, C, 80, method="cholesky")
        top = tries[np.argsort(-score(tries))[:20]]
        gap = top - mean
        C = 0.8 * C + 0.2 * (gap.T @ gap / 20) + np.eye(parts + 1) * 1e-8
        mean = top.mean(axis=0)
    slope = np.exp(mean[:parts] - mean[:parts].mean())
    total = np.r_[0, np.cumsum(slope)] / slope.sum()
    u = (now - start) / np.pi
    return (np.floor(u) + np.interp(u % 1, grid, total)) * np.pi + mean[parts]


def _onward(now, hold, P, half):
    """The smoothest forward motion in which the pairs are half a circle apart."""
    n = len(now)
    G = np.diff(np.eye(n), axis=0)
    r = P @ now - half
    w = 1 / (1 + (r / np.radians(4)) ** 2) / np.radians(0.6) ** 2 / 3
    back = np.diff(now) - np.radians(0.03)
    b = np.where(back < 0, 1 / np.radians(0.05) ** 2, 0)
    H = hold + (P.T * w) @ P + (G.T * b) @ G + np.eye(n) * 0.5
    return now - np.linalg.solve(H, hold @ now + P.T @ (w * r) + G.T @ (b * back))


def straighten(slices, fix, shift, jerk=0.12, rounds=80):
    """Undo speed changes that bent the walls, looking only at the walls' outline.

    An unbroken stretch of wall can turn corners, but it can't slant or jump sideways. So
    each stretch is taken as walls that run squarely, and the angles are set to make it so.
    """
    n = len(slices)
    if n > MOST:
        some = _thinned(n)
        part = straighten([slices[i] for i in some], fix, np.asarray(shift)[some], jerk, rounds)
        return np.interp(np.arange(n), some, part)
    jerk = jerk * max(1.0, 437 / n)
    base = np.array([float(np.mean(t)) for t, _ in slices])
    k, turn, angle, far = _readings(slices).T
    k = k.astype(int)
    p = place(fix, turn + np.asarray(shift)[k], angle, far)
    rows = _outline(p, k)
    if len(rows) < 100:
        return np.array(shift)
    whole = np.radians(base + shift)
    s, reach, bearing = rows[:, 0].astype(int), rows[:, 1], rows[:, 2]
    rest = np.unwrap(bearing - whole[s], period=2 * np.pi)
    # Chains: one side of the lidar, slice after slice, with no jump in distance.
    side = (np.sin(bearing - whole[s]) > 0).astype(int)
    chains = []
    for w in (0, 1):
        i = np.flatnonzero(side == w)
        gap = (np.diff(s[i]) > 3) | (np.abs(np.diff(reach[i])) > 0.10 + 0.05 * reach[i][1:])
        chains += [c for c in np.split(i, np.flatnonzero(gap) + 1) if len(c) >= 8]
    if not chains:
        return np.array(shift)
    D = np.diff(np.eye(n), 2, axis=0) / np.radians(jerk)
    hold = D.T @ D
    now, square = whole.copy(), None
    pairs = same_views(slices)
    if len(pairs):
        P = np.zeros((len(pairs), n))
        P[np.arange(len(pairs)), pairs[:, 0]], P[np.arange(len(pairs)), pairs[:, 1]] = -1, 1
        for _ in range(12):                     # first only the pairs, turning one way
            now = _onward(now, hold, P, np.pi)
        with progress.span(0.25, 0.6):
            now = _unstretch(now, s, rest, reach)
    G = np.diff(np.eye(n), axis=0)
    for turns in range(rounds):
        progress.at(0.6 + 0.4 * turns / rounds)
        x, y = reach * np.cos(now[s] + rest), reach * np.sin(now[s] + rest)
        way = np.full(len(s), np.nan)
        length = np.zeros(len(s))
        for c in chains:
            for w in (3, 6, 10):
                a, b = np.clip(np.arange(len(c)) - w, 0, None), np.clip(np.arange(len(c)) + w, None, len(c) - 1)
                dx, dy = x[c[b]] - x[c[a]], y[c[b]] - y[c[a]]
                new = np.isnan(way[c]) & ((np.hypot(dx, dy) > 0.3) | (w == 10))
                way[c[new]], length[c[new]] = np.arctan2(dy, dx)[new], np.hypot(dx, dy)[new]
        if square is None:
            tries = np.radians(np.arange(0, 90, 0.5))
            ok = ~np.isnan(way)
            gap = (way[ok][:, None] - tries + np.pi / 4) % (np.pi / 2) - np.pi / 4
            square = tries[np.exp(-(gap / 0.08) ** 2).sum(0).argmax()]
        if turns % 4 == 0:
            runs = []
            for c in chains:
                off = np.degrees(np.stack([np.abs((way[c] - square - a + np.pi / 2) % np.pi - np.pi / 2)
                                           for a in (0, np.pi / 2)], 1))
                label = _label(np.nan_to_num(off, nan=45.0))
                for part in np.split(np.arange(len(c)), np.flatnonzero(np.diff(label)) + 1):
                    if label[part[0]] < 2 and len(part) >= 5:
                        runs.append((c[part], label[part[0]]))
            if len(runs) < 3:
                return np.array(shift)
        H, g = hold + np.eye(n) * 0.5, hold @ now
        for i, label in runs:
            normal = square + (np.pi / 2 if label == 0 else 0)
            b = now[s[i]] + rest[i]
            if np.cos(b - normal).mean() < 0:
                normal += np.pi
            at = reach[i] * np.cos(b - normal)
            swing = -reach[i] * np.sin(b - normal)
            r = at - np.median(at)
            loose = 0.25 if turns < rounds / 2 else 0.06
            w = 1 / (1 + (r / loose) ** 2) / 0.02 ** 2 / 4
            r = at - np.average(at, weights=w)
            row = np.bincount(s[i], w * swing, n)          # the wall's own distance is free
            H += np.diag(np.bincount(s[i], w * swing ** 2, n)) - np.outer(row, row) / w.sum()
            g += np.bincount(s[i], w * swing * r, n)
        if len(pairs):
            r = P @ now - np.pi
            w = 1 / (1 + (r / np.radians(2)) ** 2) / np.radians(0.6) ** 2 / 3
            H, g = H + (P.T * w) @ P, g + (P.T * w) @ r
        r = np.diff(now) - np.radians(0.03)     # the table never turns backwards
        w = np.where(r < 0, 1 / np.radians(0.05) ** 2, 0)
        H, g = H + (G.T * w) @ G, g + (G.T * w) @ r
        step = np.linalg.solve(H, -g)
        now = now + np.clip(step, -0.05, 0.05)
    new = np.degrees(now) - base
    return new - new.mean()                     # which way the room faces doesn't matter
