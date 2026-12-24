"""Works out how a hand-spun lidar was turning, using only its own scans.

The lidar lies on its side, so each lidar turn is a vertical slice through the
room. After the stand has turned 180 degrees the lidar sees the same slice again,
mirrored left to right. Finding those pairs gives the spin's speed, and how it
sped up and slowed down. The mirror line also shows which way is vertical.
"""
import numpy as np

BINS = 180          # 2-degree bins around each slice
MAX_SLICES = 320    # enough to match on; keeps the work quick


class SpinError(Exception):
    pass


def _profiles(turns):
    """One row per turn: log distance in each bin, with gaps filled in."""
    centers = np.arange(BINS)
    rows = []
    for _, _, points in turns:
        a = np.asarray(points, float)
        a = a[a[:, 1] >= 150]  # leave out the stand itself
        bins = np.round(a[:, 0] * BINS / 360).astype(int) % BINS
        total = np.bincount(bins, np.log(np.clip(a[:, 1], 100, 10000)), BINS)
        count = np.bincount(bins, minlength=BINS)
        have = count > 0
        rows.append(np.interp(centers, centers[have], total[have] / count[have],
                              period=BINS))
    return np.array(rows)


def _find_half_turn(p):
    """Return (lag, mirror, score): the slices in half a turn, and the mirror line.

    Slice i at bin b should match slice i + lag at bin (mirror - b).
    """
    n = len(p)
    f = np.fft.rfft(p, axis=1)
    power = (p ** 2).sum(axis=1)
    lags = np.arange(max(2, int(n * 0.30)), int(n * 0.62))
    errors = np.empty((len(lags), BINS))
    for k, lag in enumerate(lags):
        cross = np.fft.irfft((f[:n - lag] * f[lag:]).sum(axis=0), BINS)
        errors[k] = ((power[:n - lag] + power[lag:]).sum() - 2 * cross) / (n - lag)
    k, mirror = np.unravel_index(np.argmin(errors), errors.shape)
    # Compare with other lags at the same mirror line: no dip means no turning.
    score = errors[k, mirror] / max(np.median(errors[:, mirror]), 1e-9)
    around = errors[k, [(mirror - 1) % BINS, mirror, (mirror + 1) % BINS]]
    bend = around[0] - 2 * around[1] + around[2]
    fine = 0.5 * (around[0] - around[2]) / bend if bend > 0 else 0.0
    return int(lags[k]), int(mirror), mirror + float(np.clip(fine, -0.5, 0.5)), score


def _pair_up(p, lag, mirror):
    """For each slice i, find its mirrored partner j near i + lag."""
    n = len(p)
    flipped = p[:, (mirror - np.arange(BINS)) % BINS]
    reach = max(2, int(lag * 0.35))
    shifts = np.arange(-reach, reach + 1)
    rows = n - lag
    cost = np.full((rows, len(shifts)), np.nan)
    for s, shift in enumerate(shifts):
        j = np.arange(rows) + lag + shift
        ok = (j >= 0) & (j < n)
        cost[ok, s] = np.abs(p[:rows][ok] - flipped[j[ok]]).mean(axis=1)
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
    if len(turns) < 40:
        raise SpinError("That was too short. Spin slower: aim for about a minute "
                        "per circle.")
    skip = -(-len(turns) // MAX_SLICES)
    used = turns[::skip]
    p = _profiles(used)
    times = np.array([(a + b) / 2 for a, b, _ in used])
    lag, mirror, fine_mirror, score = _find_half_turn(p)
    if score > 0.75:
        raise SpinError("Couldn't match up the two halves of the spin. Check that the "
                        "lidar is on its side, and go a little past one full circle.")
    i, j = _pair_up(p, lag, mirror)

    # Smoothest motion in which every pair is 180 degrees apart.
    n = len(used)
    pairs = np.zeros((len(i), n))
    pairs[np.arange(len(i)), i], pairs[np.arange(len(i)), j] = -1, 1
    bend = np.diff(np.eye(n), 2, axis=0) * lag ** 1.5 * 0.1
    first = np.zeros((1, n))
    first[0, 0] = 100
    degrees = np.linalg.lstsq(
        np.concatenate((pairs, bend, first)),
        np.concatenate((np.full(len(i), 180.0), np.zeros(n - 2), [0.0])), rcond=None)[0]
    degrees = np.maximum.accumulate(degrees)
    speed = (degrees[-1] - degrees[0]) / (times[-1] - times[0])

    # The mirror line is vertical. Take the nearer end as the floor.
    roll = -fine_mirror * 360 / BINS / 2
    middle = np.median(p, axis=0)
    up = int(round(-roll * BINS / 360)) % BINS
    near = np.arange(-7, 8)
    if middle[(up + near) % BINS].mean() < middle[(up + BINS // 2 + near) % BINS].mean():
        roll += 180
    return times, degrees, (roll + 180) % 360 - 180, 360 / speed


def uneven(times, degrees):
    """True if the speed changed so much that the angles can't be trusted."""
    quarters = np.interp(np.linspace(times[0], times[-1], 5), times, degrees)
    speeds = np.diff(quarters)
    # The solver smooths changes out: a spin that halves its speed measures about 0.77.
    return bool(speeds.min() < 0.8 * speeds.max())


def to_slices(turns, times, degrees):
    """Give every point its own stand angle, and keep one full circle."""
    slices = []
    for start, end, points in turns:
        if not points:
            continue
        a = np.asarray(points, float)
        when = start + a[:, 0] / 360 * (end - start)
        # Carry on at the edge speed for the half slice beyond either end.
        d = np.interp(when, times, degrees)
        d += np.minimum(when - times[0], 0) * (degrees[1] - degrees[0]) / (times[1] - times[0])
        if d.max() <= 360:
            slices.append((d, points))
    return slices
