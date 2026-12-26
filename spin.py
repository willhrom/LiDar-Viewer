"""Works out how a hand-spun lidar was turning, using only its own scans.

The lidar lies on its side, so each lidar turn is a vertical slice through the
room. After the stand has turned 180 degrees the lidar sees the same slice again,
mirrored left to right. Finding those pairs gives the spin's speed, and how it
sped up and slowed down. The mirror line also shows which way is vertical.
"""
import numpy as np

BINS = 180          # 2-degree bins around each slice
MAX_SLICES = 640    # keeps the work quick
PER_HALF = 60       # slices per half circle: enough to follow the speed
SMOOTH = 0.5        # how strongly to prefer a steady spin
STIFF = 4000        # how strongly the wall correction keeps the spin steady


class SpinError(Exception):
    pass


def _profiles(turns):
    """Return (log distances, seen), one row per turn and one column per bin.

    seen is 0 where there is no reading. The table under the lidar often blocks
    half the view, so gaps have to be left out of every comparison, not guessed.
    """
    rows, seen = np.zeros((len(turns), BINS)), np.zeros((len(turns), BINS))
    for k, (_, _, points) in enumerate(turns):
        a = np.asarray(points, float)
        a = a[a[:, 1] >= 150]  # leave out the stand and the table
        bins = np.round(a[:, 0] * BINS / 360).astype(int) % BINS
        total = np.bincount(bins, np.log(np.minimum(a[:, 1], 10000)), BINS)
        count = np.bincount(bins, minlength=BINS)
        seen[k] = count > 0
        rows[k] = total / np.maximum(count, 1)
    middle = rows.sum() / max(seen.sum(), 1)
    return (rows - middle) * seen, seen


def _find_half_turn(p, seen):
    """Return (lag, mirror, score): the slices in half a turn, and the mirror line.

    Slice i at bin b should match slice i + lag at bin (mirror - b). That is true
    after half a circle, but also after 1.5, 2.5 and so on. When the user goes round
    several times, the first good match is the real one.
    """
    n = len(p)
    f, g, h = (np.fft.rfft(x, axis=1) for x in (p, p ** 2, seen))
    lags = np.arange(0, max(4, int(n * 0.62)))
    errors = np.empty((len(lags), BINS))
    typical = seen.sum() / n
    for k, lag in enumerate(lags):
        a, b = slice(0, n - lag), slice(lag, n)
        total = np.fft.irfft((g[a] * h[b] + h[a] * g[b] - 2 * f[a] * f[b]).sum(axis=0),
                             BINS)
        both = np.fft.irfft((h[a] * h[b]).sum(axis=0), BINS) / (n - lag)
        errors[k] = np.where(both > 0.6 * typical,
                             total / (n - lag) / np.maximum(both, 1), np.inf)
    # The mirror line is a property of the mount, so every lag shares it.
    candidates = errors[3:]
    mirror = int(np.unravel_index(np.argmin(candidates), candidates.shape)[1])
    line = errors[:, [(mirror - 1) % BINS, mirror, (mirror + 1) % BINS]].min(axis=1)
    usual = max(np.median(line[np.isfinite(line)]), 1e-9)
    floor = line[3:].min()
    # A symmetrical room can match at once, so wait for the match to get worse first.
    start = 1
    while start < len(line) - 1 and line[start] < floor + 0.5 * (usual - floor):
        start += 1
    good = floor + 0.35 * (usual - floor)
    lag = None
    for k in range(max(start, 3), len(line) - 1):
        if line[k] <= good and line[k] <= line[k - 1] and line[k] <= line[k + 1]:
            stop = k  # take the bottom of this dip, not its first wobble
            while stop < len(line) and line[stop] <= good:
                stop += 1
            lag = k + int(np.argmin(line[k:stop]))
            break
    if lag is None:
        return 0, mirror, float(mirror), 1.0
    around = errors[lag, [(mirror - 1) % BINS, mirror, (mirror + 1) % BINS]]
    bend = around[0] - 2 * around[1] + around[2]
    fine = 0.5 * (around[0] - around[2]) / bend if 0 < bend < np.inf else 0.0
    return lag, mirror, mirror + float(np.clip(fine, -0.5, 0.5)), line[lag] / usual


def _pair_up(p, seen, lag, mirror):
    """For each slice i, find its mirrored partner j near i + lag."""
    n = len(p)
    order = (mirror - np.arange(BINS)) % BINS
    flipped, flipped_seen = p[:, order], seen[:, order]
    reach = max(1, int(lag * 0.35))
    shifts = np.arange(-reach, reach + 1)
    rows = n - lag
    cost = np.full((rows, len(shifts)), np.nan)
    for s, shift in enumerate(shifts):
        j = np.arange(rows) + lag + shift
        ok = (j >= 0) & (j < n)
        both = seen[:rows][ok] * flipped_seen[j[ok]]
        gap = np.abs(p[:rows][ok] - flipped[j[ok]]) * both
        cost[ok, s] = gap.sum(axis=1) / np.maximum(both.sum(axis=1), 1)
    typical = np.nanmedian(cost)
    outside = np.isnan(cost)
    cost[outside] = typical * 3
    # Cheapest path whose lag changes by at most one slice per step.
    change = typical * 0.05
    best, came = cost[0].copy(), np.zeros((rows, len(shifts)), int)
    for i in range(1, rows):
        padded = np.concatenate(([np.inf], best, [np.inf]))
        options = np.stack([padded[:-2] + change, padded[1:-1], padded[2:] + change])
        pick = options.argmin(axis=0)
        came[i] = np.arange(len(shifts)) + pick - 1
        best = options.min(axis=0) + cost[i]
    s, path = int(best.argmin()), np.empty(rows, int)
    for i in range(rows - 1, -1, -1):
        path[i] = s
        s = came[i, s]
    i = np.arange(rows)
    good = ~outside[i, path]
    return i[good], (i + lag + shifts[path])[good]


def solve(turns):
    """turns: [(start_time, end_time, [(angle_deg, distance_mm), ...]), ...]

    Returns (times, stand_degrees, roll, seconds_per_circle).
    """
    turns = [t for t in turns if sum(d >= 150 for _, d in t[2]) >= 40]
    if len(turns) < 15:
        raise SpinError("That recording was too short. Keep recording until the lidar "
                        "has gone all the way round at least once.")
    turns = turns[::-(-len(turns) // 1200)]   # a long scan turns slowly enough for this
    everything, seen = _profiles(turns)
    lag, mirror, fine_mirror, score = _find_half_turn(everything, seen)
    if not lag or score > 0.75:
        raise SpinError("Couldn't tell how the lidar was turning. Turn the whole unit "
                        "like a lazy Susan, at least once all the way round.")
    skip = max(1, lag // PER_HALF, -(-len(turns) // MAX_SLICES))
    used, p = turns[::skip], everything[::skip]
    lag = max(1, round(lag / skip))
    times = np.array([(a + b) / 2 for a, b, _ in used])
    i, j = _pair_up(p, seen[::skip], lag, mirror)

    # Smoothest motion in which every pair is 180 degrees apart.
    n = len(used)
    pairs = np.zeros((len(i), n))
    pairs[np.arange(len(i)), i], pairs[np.arange(len(i)), j] = -1, 1
    bend = np.diff(np.eye(n), 2, axis=0) * lag ** 1.5 * SMOOTH
    first = np.zeros((1, n))
    first[0, 0] = 100
    degrees = np.linalg.lstsq(
        np.concatenate((pairs, bend, first)),
        np.concatenate((np.full(len(i), 180.0), np.zeros(n - 2), [0.0])), rcond=None)[0]
    degrees = np.maximum.accumulate(degrees)
    speed = (degrees[-1] - degrees[0]) / (times[-1] - times[0])

    # The mirror line is vertical. The floor is the end that is blocked by the table,
    # or, when neither end is blocked, the nearer one.
    roll = -fine_mirror * 360 / BINS / 2
    up = int(round(-roll * BINS / 360)) % BINS
    ends = []
    for middle in (up, up + BINS // 2):
        bins = (middle + np.arange(-7, 8)) % BINS
        count = seen[:, bins].sum()
        ends.append((count / seen[:, bins].size,
                     everything[:, bins].sum() / max(count, 1)))
    (top_seen, top), (bottom_seen, bottom) = ends
    if abs(top_seen - bottom_seen) > 0.4:
        flip = top_seen < bottom_seen
    else:
        flip = top < bottom
    if flip:
        roll += 180
    return times, degrees, (roll + 180) % 360 - 180, 360 / speed


def straighten(turns, times, degrees, roll):
    """Nudge the angles so that the walls come out straight and square.

    Also finds how far the lidar sits from the stand's axis, which doubles walls.
    Returns (degrees, axis_offset_mm, side_offset_mm).

    Matching mirrored slices can't see a wobble that repeats every half circle, but
    walls can: most run in two directions, so they should line up sharply. The
    result is kept only if the whole floor plan gets sharper.
    """
    rng = np.random.default_rng(0)
    rows = []
    for start, end, points in turns:
        a = np.asarray(points, float)
        angle, d = np.radians(a[:, 0] + roll), a[:, 1] / 1000
        across, up = d * np.sin(angle), d * np.cos(angle)
        # Parts of walls: not overhead, not underfoot, and not right beside the lidar.
        keep = (np.abs(up) < 1.4) & (np.abs(across) > 0.7) & (np.abs(across) < 9)
        rows.append(np.column_stack((start + a[keep, 0] / 360 * (end - start),
                                     across[keep], up[keep])))
    data = np.concatenate(rows)
    if len(data) < 3000:
        return degrees, 0.0, 0.0
    ceiling = np.percentile(np.abs(data[:, 2]), 99)
    data = data[np.abs(data[:, 2]) < ceiling]
    data = data[np.sort(rng.permutation(len(data))[:24000])]
    when, across = data[:, 0], data[:, 1]
    base = np.radians(np.interp(when, times, degrees))

    count = max(12, min(120, int((degrees[-1] - degrees[0]) / 9)))
    knots = np.interp(np.linspace(degrees[0], degrees[-1], count),
                      np.maximum.accumulate(degrees) + np.arange(len(degrees)) * 1e-6,
                      times)
    place = np.interp(when, knots, np.arange(count))
    members = [np.flatnonzero(np.abs(place - k) < 1) for k in range(count)]
    weight = [1 - np.abs(place[m] - k) for k, m in enumerate(members)]

    offset = [0.0, 0.0]     # metres along the axis of the lidar, and sideways

    def positions(angle, which):
        c, s, side = np.cos(angle), np.sin(angle), across[which] + offset[1]
        return np.concatenate((offset[0] * c - side * s, offset[0] * s + side * c))

    def histogram(values, half, size):
        """Counts along both wall directions, spread over neighboring bins."""
        cells = int(20 / size)
        where = np.clip(((values + 10) / size).astype(int), 1, cells - 2)
        where[half:] += cells
        h = np.bincount(where, minlength=2 * cells).astype(float)
        return h[1:-1] * 0.5 + (h[:-2] + h[2:]) * 0.25

    def sharpness_of_plan(angle):
        everyone = positions(angle, slice(None))
        x, y = np.split(((everyone + 10) / 0.05).astype(int).clip(0, 399), 2)
        h = np.minimum(np.bincount(x * 400 + y), 12).astype(float)
        h = h[h > 0] / h.sum()
        return (h * np.log(h)).sum()

    n = len(across)
    turns_to_try = np.radians(np.arange(0, 90))
    square = turns_to_try[np.argmax([
        (histogram(positions(base + q, slice(None)), n, 0.06) ** 2).sum()
        for q in turns_to_try])]
    shift = np.zeros(count)
    angle = base + square

    def find_offset(size, reach, step):
        """Try nearby offsets and keep the one that lines the walls up best."""
        middle, best = list(offset), None
        for a in np.arange(-reach, reach + step / 2, step):
            for b in np.arange(-reach, reach + step / 2, step):
                offset[:] = middle[0] + a, middle[1] + b
                h = histogram(positions(angle, slice(None)), n, size)
                value = (h ** 2).sum()
                if best is None or value > best[0]:
                    best = value, tuple(offset)
        offset[:] = best[1]

    plain = sharpness_of_plan(angle)
    find_offset(0.08, 0.10, 0.02)
    for size, steps in ((0.12, (6, 3)), (0.08, (4, 2, 1)), (0.05, (2, 1, 0.5)),
                        (0.04, (1, 0.5, 0.25))):
        steps = np.radians([s * sign for s in steps for sign in (1, -1)])
        for _ in range(3):
            total = histogram(positions(angle, slice(None)), n, size)
            for k in rng.permutation(count):
                m, w = members[k], weight[k]
                if len(m) < 10:
                    continue
                without = total - histogram(positions(angle[m], m), len(m), size)

                def cost(change):
                    h = histogram(positions(angle[m] + change * w, m), len(m), size)
                    near = [shift[j] for j in (k - 1, k + 1) if 0 <= j < count]
                    bend = sum((shift[k] + change - v) ** 2 for v in near)
                    return -((without + h) ** 2).sum() / n + bend * STIFF, h

                options = [cost(c) for c in (0.0, *steps)]
                best = min(range(len(options)), key=lambda i: options[i][0])
                if best:
                    shift[k] += steps[best - 1]
                    angle[m] += steps[best - 1] * w
                total = without + options[best][1]
        find_offset(size, 0.03, 0.01)
    find_offset(0.03, 0.01, 0.0025)
    if sharpness_of_plan(angle) <= plain:
        return degrees, 0.0, 0.0
    fixed = degrees + np.degrees(np.interp(times, knots, shift) + square)
    return np.maximum.accumulate(fixed), offset[0] * 1000, offset[1] * 1000


def uneven(times, degrees):
    """True if the speed changed so much that the angles can't be trusted."""
    pieces = max(4, int((degrees[-1] - degrees[0]) / 100))
    speeds = np.diff(np.interp(np.linspace(times[0], times[-1], pieces + 1),
                               times, degrees))
    # The solver smooths changes out: a spin that halves its speed measures about 0.77.
    return bool(speeds.min() < 0.8 * speeds.max())


def to_slices(turns, times, degrees):
    """Give every point its own stand angle. Extra circles fill in more detail."""
    slices = []
    for start, end, points in turns:
        if not points:
            continue
        a = np.asarray(points, float)
        when = start + a[:, 0] / 360 * (end - start)
        # Carry on at the edge speed for the half slice beyond either end.
        d = np.interp(when, times, degrees)
        d += np.minimum(when - times[0], 0) * (degrees[1] - degrees[0]) / (times[1] - times[0])
        if when[-1] <= times[-1] + (end - start):
            slices.append((d, points))
    return slices
