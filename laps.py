"""Finds how a hand-turned lidar really moved, slice by slice.

A hand pushes unevenly, rocks the turntable a degree or three and slides it along. At the
far side of a room each of those moves a wall by several centimetres. But the ceiling is
level, so every slice shows how far it was rocked; and after half a circle the lidar sees
the same room again, so every slice can be laid onto what the other passes saw.
"""
import warnings

import numpy as np

import progress
import refine
import room

# How the lidar was moved at each slice, on top of the mount: degrees turned, metres slid
# in x and y, and degrees leaned out of and rolled within the scan plane.
TURN, X, Y, LEAN, ROLL = range(5)
ACROSS, DOWN = 720, 120          # cells of the view that slices are compared in


def place(fix, motion, turn, angle, far):
    """refine.place for readings that each have their own motion (a row of five)."""
    fix = list(fix)
    fix[0], fix[1] = fix[0] + motion[:, ROLL], fix[1] + motion[:, LEAN]
    p = refine.place(fix, turn + motion[:, TURN], angle, far)
    p[:, 0] += motion[:, X]
    p[:, 1] += motion[:, Y]
    return p


def rebuild(slices, fix, motion, least=0.15):
    """Every reading of a scan as points, in the order they were measured."""
    k, turn, angle, far = refine._readings(slices, least).T
    return place(fix, motion[k.astype(int)], turn, angle, far)


def _curve(value, weight, stiff, bend=np.inf, forward=False):
    """The smoothest curve through values with these weights. Lone jumps are ignored.

    stiff: how much its slope usually changes from one value to the next.
    """
    n = len(value)
    x, hold, back = value.astype(float).copy(), np.full(n - 2, 1 / stiff ** 2), np.zeros(n - 1)
    for _ in range(20):
        d0, d1, d2 = weight.copy(), np.zeros(n - 1), np.zeros(n - 2)
        d0[:-2] += hold
        d0[1:-1] += 4 * hold
        d0[2:] += hold
        d1[:-1] -= 2 * hold
        d1[1:] -= 2 * hold
        d2 += hold
        d0[:-1] += back
        d0[1:] += back
        d1 -= back
        new = _banded(d0 + 1e-9, d1, d2, weight * value)
        moved, x = np.abs(new - x).max(), new
        if forward:
            back = np.where(np.diff(x) < -0.02, 1e3, back * 0.5)
        if np.isfinite(bend):
            hold = 1 / stiff ** 2 / (1 + (np.diff(x, 2) / (bend * stiff)) ** 2)
        if moved < 1e-4:
            break
    return x


def _banded(d0, d1, d2, right):
    """Solve a symmetric system with two bands beside the diagonal."""
    a, b, c, y = d0.tolist(), d1.tolist() + [0.0], d2.tolist() + [0.0, 0.0], right.tolist()
    n = len(a)
    for i in range(n):
        p = a[i]
        if i + 1 < n:
            f = b[i] / p
            a[i + 1] -= f * b[i]
            y[i + 1] -= f * y[i]
            if i + 2 < n:
                b[i + 1] -= f * c[i]
                g = c[i] / p
                a[i + 2] -= g * c[i]
                y[i + 2] -= g * y[i]
    for i in range(n - 1, -1, -1):
        v = y[i]
        if i + 1 < n:
            v -= b[i] * y[i + 1]
        if i + 2 < n:
            v -= c[i] * y[i + 2]
        y[i] = v / a[i]
    return np.array(y)


def rocking(slices, fix):
    """How far the ceiling, or else the floor, slopes in every slice: degrees, or None."""
    fix = np.array(fix, float)
    fix[4:] = 0
    k, _, angle, far = refine._readings(slices).T
    k, n = k.astype(int), len(slices)
    p = refine.place(fix, np.zeros(len(k)), angle, far)
    y, z = p[:, 1], p[:, 2]
    found = np.full((2, n), np.nan)
    tries = np.tan(np.radians(np.arange(-7, 7.1, 0.5)))
    for w, side in enumerate((z, -z)):
        if (side > 0.3).sum() < 500:
            continue
        h, edges = np.histogram(side[side > 0.3], np.arange(0.3, 6, 0.02))
        level = (edges[h.argmax()] + 0.01) * (1 if w == 0 else -1)
        near = np.flatnonzero(np.abs(z - level) < 0.05 + 0.13 * np.abs(y))
        kk, yy, dz = k[near], y[near], z[near] - level
        # The slope that holds most readings of the slice, then a careful fit.
        votes = np.stack([np.bincount(kk, np.abs(dz - t * yy) < 0.03, n) for t in tries])
        slope, height = tries[votes.argmax(axis=0)], np.zeros(n)
        for turn in range(15):
            off = dz - slope[kk] * yy - height[kk]
            m = 1 / (1 + (off / 0.012) ** 2) * (np.abs(off) < 0.07)
            s = [np.bincount(kk, m * v, n) for v in (1, yy, yy * yy, dz, yy * dz)]
            det = s[0] * s[2] - s[1] ** 2
            ok = det > 1e-3
            det = np.where(ok, det, 1)
            slope = np.where(ok, (s[0] * s[4] - s[1] * s[3]) / det, slope)
            height = np.where(ok, (s[2] * s[3] - s[1] * s[4]) / det, 0)
        close = np.abs(dz - slope[kk] * yy - height[kk]) < 0.02
        count = np.bincount(kk, close, n)
        wide = np.sqrt(np.maximum(np.bincount(kk, close * yy ** 2, n) / np.maximum(count, 1)
                                  - (np.bincount(kk, close * yy, n) / np.maximum(count, 1)) ** 2, 0))
        good = (count >= 25) & (wide > 0.35) & (np.abs(height) < 0.12)
        found[w, good] = np.degrees(np.arctan(slope[good]))
    both = np.isfinite(found).all(axis=0)
    if both.sum() > 20:                      # a floor or ceiling that isn't quite level
        found[1] -= np.median(found[1, both] - found[0, both])
    tilt = np.where(np.isfinite(found[0]), found[0], found[1])
    ok = np.isfinite(tilt)
    if ok.mean() < 0.4:
        return None
    filled = np.interp(np.arange(n), np.flatnonzero(ok), tilt[ok])
    middle = np.median(np.stack([np.roll(filled, i) for i in range(-3, 4)]), axis=0)
    trust = np.where(ok, 1 / 0.15 ** 2 / (1 + ((filled - middle) / 0.4) ** 2), 1e-4)
    return _curve(filled, trust, 0.15)


def _table(slices, fix, motion, base):
    """What each slice saw to either side: (n, 2, DOWN) logs of distance, and the bearings."""
    k, turn, angle, far = refine._readings(slices).T
    k, n = k.astype(int), len(slices)
    p = place(fix, motion[k], turn, angle, far)
    now = base + motion[:, TURN]
    r = np.maximum(np.linalg.norm(p, axis=1), 0.05)
    bearing = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) - now[k]) % 360
    side = (bearing > 180).astype(int)
    down = np.minimum((np.arccos(np.clip(p[:, 2] / r, -1, 1)) / np.pi * DOWN).astype(int), DOWN - 1)
    key = (k * 2 + side) * DOWN + down
    order = np.lexsort((r, key))
    cells, first, count = np.unique(key[order], return_index=True, return_counts=True)
    table = np.full(n * 2 * DOWN, np.nan, np.float32)
    table[cells] = np.log(r[order][first + count // 2])
    level = np.abs(down - DOWN / 2) < DOWN / 4
    middle = [float(np.median(bearing[level & (side == s)])) for s in (0, 1)]
    return table.reshape(n, 2, DOWN), middle


def _panorama(points):
    """What a lidar at the origin would see of these points: (ACROSS, DOWN) logs of distance."""
    r = np.maximum(np.linalg.norm(points, axis=1), 0.05)
    a = (np.degrees(np.arctan2(points[:, 1], points[:, 0])) / 360 * ACROSS).round().astype(int) % ACROSS
    d = np.minimum((np.arccos(np.clip(points[:, 2] / r, -1, 1)) / np.pi * DOWN).astype(int), DOWN - 1)
    key = a * DOWN + d
    order = np.lexsort((r, key))
    cells, first, count = np.unique(key[order], return_index=True, return_counts=True)
    view = np.full(ACROSS * DOWN, np.nan, np.float32)
    view[cells] = np.log(r[order][first + count // 4])       # what's in front hides the rest
    return view.reshape(ACROSS, DOWN)


def align(slices, fix, motion, rounds=4, reach=30.0, quickest=6.0, anchor=None):
    """Turn every slice to where it matches what the other passes saw. Returns the motion.

    All angles within reach are tried, and of all ways to go through them turning only
    forward, the one that matches best overall is taken.
    """
    motion = motion.copy()
    n = len(slices)
    base = np.array([float(np.mean(t)) for t, _ in slices])
    bend = 0.25 * min(1.0, 700 / n) ** 0.5
    weight = np.sin((np.arange(DOWN) + 0.5) * np.pi / DOWN).astype(np.float32)
    weight[:DOWN // 10] = weight[-(DOWN // 10):] = 0
    known = None if anchor is None else _panorama(anchor)
    for turns in progress.steps(range(rounds)):
        now = base + motion[:, TURN]
        table, middle = _table(slices, fix, motion, base)
        group = np.floor((now - now.min()) / 180).astype(int)
        groups = int(group.max()) + 1
        if groups < 2 and anchor is None:
            break
        seen = np.full((groups, ACROSS, DOWN), np.nan, np.float32)
        for g in range(groups):
            mine = np.flatnonzero(group == g)
            if len(mine) < 4:
                continue
            for s in (0, 1):
                at = (now[mine] + middle[s]) / 360 * ACROSS
                order = np.argsort(at)
                i, at = mine[order], at[order]
                x = np.arange(np.ceil(at[0]), np.floor(at[-1]) + 1)
                j = np.clip(np.searchsorted(at, x), 1, len(at) - 1)
                gap = np.maximum(at[j] - at[j - 1], 1e-6)
                t = ((x - at[j - 1]) / gap)[:, None]
                u, v = table[i[j - 1], s], table[i[j], s]
                mixed = np.where(np.abs(u - v) < 0.12, u * (1 - t) + v * t, np.where(t < 0.5, u, v))
                ok = gap < 12
                spot = x[ok].astype(int) % ACROSS
                seen[g, spot] = np.where(np.isfinite(seen[g, spot]), seen[g, spot], mixed[ok])
        half = int((reach if turns == 0 else reach / 3) / 360 * ACROSS)
        tries = np.arange(-half, half + 1)
        cost = np.full((n, len(tries)), 0.2, np.float32)
        spot = np.round(now / 360 * ACROSS).astype(int)
        for g in range(groups):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")          # cells that no other pass saw
                rest = np.nanmedian(seen[np.arange(groups) != g], axis=0) if groups > 1 \
                    else np.full((ACROSS, DOWN), np.nan, np.float32)
            if anchor is not None:             # the other scans count before its own passes
                rest = np.where(np.isfinite(known), known, rest)
            for i in np.flatnonzero(group == g):
                total, parts = 0, 0
                for s in (0, 1):
                    there = rest[(spot[i] + tries + round(middle[s] / 360 * ACROSS)) % ACROSS]
                    off = np.minimum(np.abs(there - table[i, s]), 0.25)
                    here = np.isfinite(off)
                    total = total + np.where(here, off, 0) @ weight
                    parts = parts + here @ weight
                cost[i] = np.where(parts > 8, total / np.maximum(parts, 1e-6), 0.2)
        path = _forward(cost, spot, int(quickest / 360 * ACROSS * max(1.0, 700 / n)))
        around = np.take_along_axis(cost, np.clip(path[:, None] + [-1, 0, 1], 0, len(tries) - 1), 1)
        sharp = around[:, 0] - 2 * around[:, 1] + around[:, 2]
        part = np.where(sharp > 1e-6, (around[:, 0] - around[:, 2]) / 2 / np.maximum(sharp, 1e-6), 0)
        new = (spot + tries[path] + np.clip(part, -0.5, 0.5)) * 360 / ACROSS
        trust = np.clip(sharp / max(np.median(sharp), 1e-6), 0.02, 3) / 0.35 ** 2
        new = _curve(new, trust.astype(float), bend, 3, True)
        motion[:, TURN] += new - now - np.median(new - now)
    return motion


def _forward(cost, spot, most):
    """The cheapest way through a table of costs that never turns back: one column per row."""
    n, wide = cost.shape
    total, came = cost[0].astype(float), np.zeros((n, wide), np.int16)
    here = np.arange(wide)
    for i in range(1, n):
        source = here[:, None] + spot[i] - spot[i - 1] - np.arange(most + 1)
        value = np.where((source >= 0) & (source < wide), total[np.clip(source, 0, wide - 1)], np.inf)
        best = value.argmin(axis=1)
        came[i] = np.clip(source[here, best], 0, wide - 1)
        total = np.minimum(value[here, best], 1e6) + cost[i]
    path = np.empty(n, int)
    path[-1] = total.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = came[i, path[i]]
    return path


def unbend(slices, fix, motion):
    """Undo a stretch that every lap shares, by what makes the walls run straight."""
    base = np.array([float(np.mean(t)) for t, _ in slices])
    k, turn, angle, far = refine._readings(slices).T
    k = k.astype(int)
    rows = refine._outline(place(fix, motion[k], turn, angle, far), k)
    if len(rows) < 100:
        return motion
    if len(rows) > 6000:
        rows = rows[np.isin(rows[:, 0].astype(int) % -(-len(rows) // 6000), 0)]
    whole = np.radians(base + motion[:, TURN])
    s, reach, bearing = rows[:, 0].astype(int), rows[:, 1], rows[:, 2]
    rest = np.unwrap(bearing - whole[s], period=2 * np.pi)
    new = np.degrees(refine._unstretch(whole, s, rest, reach)) - base
    out = motion.copy()
    turned = np.radians(np.mean(new - motion[:, TURN]))     # the slide turns with the room
    c, sn = np.cos(turned), np.sin(turned)
    out[:, X] = motion[:, X] * c - motion[:, Y] * sn
    out[:, Y] = motion[:, X] * sn + motion[:, Y] * c
    out[:, TURN] = new
    return out


def _knots(n, every):
    """Weights that spread smooth unknowns, one per so many slices, over the slices."""
    m = max(4, int(np.ceil(n / every)) + 1)
    at = np.arange(n) * (m - 1) / max(n - 1, 1)
    i = np.minimum(at.astype(int), m - 2)
    out = np.zeros((n, m))
    out[np.arange(n), i], out[np.arange(n), i + 1] = 1 - at + i, at - i
    return out


def settle(slices, fix, motion, sizes=(0.3, 0.25, 0.2, 0.2, 0.15, 0.15, 0.12, 0.12, 0.10, 0.10),
           readings=120000, firm=0.5, anchor=None):
    """Fit the mount and every slice's motion together, so that all passes agree and the
    walls come out flat, upright and square. firm: how much the walls' squareness counts.
    anchor: points of the same room from elsewhere, to be laid onto. Returns (fix, motion)."""
    n = len(slices)
    if n > refine.MOST:
        some = refine._thinned(n)
        fix, part = settle([slices[i] for i in some], fix, motion[some], sizes, readings, firm,
                           anchor)
        change = part - motion[some]
        return fix, motion + np.stack([np.interp(np.arange(n), some, change[:, c])
                                       for c in range(5)], 1)
    k, turn, angle, far = refine._readings(slices).T
    if len(k) > readings:
        pick = np.sort(np.random.default_rng(0).permutation(len(k))[:readings])
        k, turn, angle, far = k[pick], turn[pick], angle[pick], far[pick]
    k = k.astype(int)
    fix, motion = np.array(fix, float), motion.copy()
    first, began, facing = fix.copy(), motion.copy(), None
    base = np.array([float(np.mean(t)) for t, _ in slices])
    circles = max(np.ptp(base + motion[:, TURN]) / 360, 1)
    lap = n / circles
    spread = [np.eye(n)] + [_knots(n, lap / 10)] * 2 + [_knots(n, lap / 16)] + [_knots(n, lap / 16)]
    ends = np.cumsum([0] + [s.shape[1] for s in spread])
    many, m = ends[-1], len(fix)
    bend, step = np.diff(np.eye(n), 2, axis=0), np.diff(np.eye(n), axis=0)
    # What each kind of motion usually does: how large it gets, and how fast it changes.
    usual, change = (None, 0.10 if anchor is None else 0.3, 0.10 if anchor is None else 0.3, 1.5, 0.3), (None, 0.025, 0.025, 0.6, 0.2)
    held = []
    for c in range(1, 5):
        e = np.eye(spread[c].shape[1])
        d = np.diff(e, axis=0)
        held.append(e / usual[c] ** 2 + d.T @ d / change[c] ** 2)
    value = [None] + [np.linalg.lstsq(spread[c], motion[:, c], rcond=None)[0] for c in range(1, 5)]
    for c in range(1, 5):
        motion[:, c] = spread[c] @ value[c]
    jerk = 0.25 * max(1.0, 437 / n)
    turns = 0
    for size in progress.steps(sizes):
        for _ in range(2):
            p = place(fix, motion[k], turn, angle, far)
            whole = base + motion[:, TURN]
            group = np.floor((whole[k] - whole.min()) / 180).astype(int)
            groups = int(group.max()) + 1
            if groups < 2 and anchor is None:
                return fix, motion
            if anchor is None:
                cube, patches = refine._patches(p, group, groups, size)
            else:                              # as one more pass, which stays where it is
                cube, patches = refine._patches(np.concatenate((p, anchor)), np.concatenate(
                    (group, np.full(len(anchor), groups))), groups + 1, size)
            keys = cube(p)
            middle, normal, ok = np.zeros_like(p), np.zeros_like(p), np.zeros(len(p), bool)
            for g in range(groups):
                mine = group == g
                middle[mine], normal[mine], ok[mine] = (part[keys[mine]] for part in patches[g])
            r = ((p - middle) * normal).sum(axis=1)
            ok &= np.abs(r) < 0.6 * size
            if turns % 4 == 0:
                floor, ceiling = room.levels(p)
                surfaces = [("flat", 0.0, ceiling), ("flat", 0.0, floor)]
            # The floor and the ceiling are level, so they hold what rocks.
            which = refine._choose(p, surfaces, min(0.12, size))
            for s, surface in enumerate(surfaces):
                on = which == s
                if on.sum() > 300:
                    normal[on] = (0, 0, 1)
                    r[on] = p[on, 2] - np.median(p[on, 2])
                    ok |= on
            if facing is None:
                facing = refine._direction(p, group)
            label, ways, _, _ = refine._upright(p, group, 0.45, facing, np.radians(max(8, 24 - 2 * turns)))
            turns += 1
            on, walls = np.flatnonzero(ok), np.flatnonzero(label >= 0)
            rows = np.concatenate((on, walls))
            N, R = normal[on], r[on]
            if len(walls):
                bit = label[walls]
                middles = np.stack([np.bincount(bit, p[walls, a]) for a in range(3)], 1) \
                    / np.bincount(bit)[:, None]
                N = np.concatenate((N, ways[bit]))
                R = np.concatenate((R, ((p[walls] - middles[bit]) * ways[bit]).sum(axis=1)))
            kk, here, move = k[rows], p[rows], motion[k[rows]]
            args = turn[rows], angle[rows], far[rows]
            G = []
            for i in range(m):
                e = 0.05 if i in (0, 1, 5, 6) else 0.001
                more = fix.copy()
                more[i] += e
                G.append(((place(more, move, *args) - here) * N).sum(axis=1) / e)
            G = np.column_stack(G)
            more = move.copy()
            more[:, TURN] += 0.05
            J = np.column_stack((((place(fix, more, *args) - here) * N).sum(axis=1) / 0.05,
                                 N[:, 0], N[:, 1], G[:, 1], G[:, 0]))
            loose = np.where(np.arange(len(R)) < len(on), 0.015, 0.03 if turns > 8 else 0.08)
            w = 1 / (1 + (R / loose) ** 2) ** 2 / 0.01 ** 2 / 6
            w[len(on):] *= firm
            H, g = np.zeros((m + many, m + many)), np.zeros(m + many)
            H[:m, :m] = (G.T * w) @ G + np.diag(1 / refine.EXPECT ** 2)
            g[:m] = (G.T * w) @ R + (fix - first) / refine.EXPECT ** 2
            for a in range(5):
                one = slice(m + ends[a], m + ends[a + 1])
                cross = np.stack([np.bincount(kk, w * J[:, a] * G[:, i], n) for i in range(m)])
                H[:m, one] = cross @ spread[a]
                H[one, :m] = H[:m, one].T
                g[one] += spread[a].T @ np.bincount(kk, w * J[:, a] * R, n)
                for b in range(a, 5):
                    two = slice(m + ends[b], m + ends[b + 1])
                    H[one, two] = (spread[a].T * np.bincount(kk, w * J[:, a] * J[:, b], n)) @ spread[b]
                    H[two, one] = H[one, two].T
                if a:
                    H[one, one] += held[a - 1]
                    g[one] += held[a - 1] @ value[a]
            own = slice(m, m + n)
            H[own, own] += bend.T @ bend / jerk ** 2 + np.eye(n) * 0.02
            g[own] += bend.T @ (bend @ whole) / jerk ** 2 + 0.02 * (motion[:, TURN] - began[:, TURN])
            back = np.diff(whole) - 0.0
            b = np.where(back < 0, 1 / 0.05 ** 2, 0)
            H[own, own] += (step.T * b) @ step
            g[own] += step.T @ (b * back)
            if len(walls):                 # each bit of wall may move, but not turn
                ww, tail = w[len(on):], slice(len(on), None)
                count = len(ways)
                E = np.zeros((m + many, count))
                E[:m] = np.stack([np.bincount(bit, -ww * G[tail, i], count) for i in range(m)])
                for a in range(5):
                    each = np.bincount(kk[tail] * count + bit, -ww * J[tail, a], n * count)
                    E[m + ends[a]:m + ends[a + 1]] = spread[a].T @ each.reshape(n, count)
                hold = np.bincount(bit, ww, count) + 1.0
                pull = np.bincount(bit, -ww * R[tail], count)
                H -= (E / hold) @ E.T
                g -= E @ (pull / hold)
            move = np.linalg.solve(H + np.eye(m + many) * 1e-6, -g)
            fix = fix + move[:m]
            motion[:, TURN] += move[own]
            for a in range(1, 5):
                value[a] = value[a] + move[m + ends[a]:m + ends[a + 1]]
                motion[:, a] = spread[a] @ value[a]
    return fix, motion


def respun(slices, stand, tilt):
    """Slices whose readings are spread by how fast the table really turned just then.

    slices: as measured. stand: degrees at the middle of each. tilt: what to add to its
    readings' angles to make it level.
    """
    out, at = [], np.arange(len(slices))
    for i, (_, points) in enumerate(slices):
        a = np.asarray(points, float).reshape(-1, 2)
        t = np.interp(i - 0.5 + a[:, 0] / 360, at, stand)
        out.append((t + stand[i] - t.mean() if len(t) else t, a + [tilt[i], 0]))
    return out


def level(slices, fix):
    """Take the rocking out of a scan: (slices, tilt of each in degrees, fix)."""
    fix = np.array(fix, float)
    base = np.array([float(np.mean(t)) for t, _ in slices])
    tilt = rocking(slices, fix)
    if tilt is None:
        return slices, np.zeros(len(slices)), fix
    middle = float(np.median(tilt))
    fix[0] += middle
    fix[5:] = 0
    return respun(slices, base, tilt - middle), tilt - middle, fix


def solve(slices, tilt, fix, shift):
    """Work out the whole motion. slices: as measured. shift: a first guess of what to add
    to each slice's angle. Returns (slices, fix, motion)."""
    base = np.array([float(np.mean(t)) for t, _ in slices])
    now = respun(slices, base + shift, tilt)
    with progress.span(0, 0.1):
        motion = align(now, fix, np.zeros((len(slices), 5)))
    # With and without straightening: whichever ends up with more wall in straight lines.
    tried = []
    with progress.span(0.1, 0.35):
        straight = unbend(now, fix, motion)
    for start, part in ((motion, 0.35), (straight, 0.53)):
        with progress.span(part, part + 0.18):
            made = settle(now, fix, start, (0.3, 0.25, 0.2, 0.15, 0.12))
        tried.append((refine.crispness(rebuild(now, *made))[1], made))
    fix, motion = max(tried, key=lambda t: t[0])[1]
    base = np.array([float(np.mean(t)) for t, _ in now])
    now = respun(slices, base + motion[:, TURN], tilt)
    motion[:, TURN] = 0
    with progress.span(0.71, 0.76):
        motion = align(now, fix, motion, 2, 10)
    with progress.span(0.76, 1):
        fix, motion = settle(now, fix, motion, (0.2, 0.15, 0.12, 0.10, 0.10))
    return now, fix, motion


def join(slices, fix, motion, anchor):
    """Lay a scan onto points of the same room that were taken from other spots.

    anchor: those points, as seen from this scan's own lidar. Returns (fix, motion)."""
    anchor = anchor[np.linalg.norm(anchor, axis=1) < 8]
    if len(anchor) > 250000:
        anchor = anchor[np.random.default_rng(0).permutation(len(anchor))[:250000]]
    with progress.span(0, 0.14):
        turned = align(slices, fix, motion, 2, 24, anchor=anchor)
    with progress.span(0.14, 1):
        return settle(slices, fix, turned, (0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.10), anchor=anchor)
