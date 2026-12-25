"""Finds what changed between two maps of the same place."""
import numpy as np

import merge

SAME, APPEARED, GONE = 0, 1, 2
STEP = 2.0            # degrees between looks when checking what a lidar could see


def _view(cloud, origin):
    """How far one lidar saw in every direction: nearest and farthest."""
    p = cloud - [*origin, 0]
    far = np.linalg.norm(p, axis=1)
    i = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360 / STEP).astype(int)
    j = ((np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(far, 1e-6), -1, 1))) + 90)
         / STEP).astype(int)
    shape = int(360 / STEP), int(180 / STEP) + 1
    near = np.full(shape, np.inf)
    np.minimum.at(near, (i % shape[0], j), far)
    # The nearest thing in the neighborhood, so that edges don't count as see-through.
    grown = near.copy()
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            grown = np.minimum(grown, np.roll(near, (a, b), (0, 1)))
    grown[~np.isfinite(near)] = 0
    return grown


def _seen_past(points, views):
    """True for places that some lidar looked straight through."""
    out = np.zeros(len(points), bool)
    for grown, origin in views:
        p = points - [*origin, 0]
        far = np.linalg.norm(p, axis=1)
        i = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360 / STEP).astype(int) % grown.shape[0]
        j = ((np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(far, 1e-6), -1, 1))) + 90)
             / STEP).astype(int)
        out |= grown[i, j] > far + 0.15 + 0.03 * far
    return out


def _keys(points, size, shift=(0, 0, 0)):
    c = np.floor(points / size).astype(np.int64) + shift + 4096
    return (c[:, 0] << 26) | (c[:, 1] << 13) | c[:, 2]


def _alone(points, others, size=0.12):
    """True for points with nothing from the other map close by."""
    known = np.unique(np.concatenate([
        _keys(others, size, (a, b, c)) for a in (-1, 0, 1) for b in (-1, 0, 1)
        for c in (-1, 0, 1)]))
    return ~np.isin(_keys(points, size), known)


def _crowded(points, least=25, size=0.3):
    """True for points in a clump, which leaves out stray readings."""
    if not len(points):
        return np.zeros(0, bool)
    _, which, count = np.unique(np.floor(points / size).astype(int), axis=0,
                                return_inverse=True, return_counts=True)
    return count[which.ravel()] >= least


def changes(before, after):
    """Compare two maps, each [(cloud, (x, y)), ...].

    Returns (cloud, kind for each point, sure, clumps), in the frame of the newer map.
    """
    old = [merge.Outline(c - [*o, 0]) for c, o in before]
    new = [(merge.Outline(c - [*o, 0]), (0.0, *o, 0.0)) for c, o in after]
    fits = merge.find_poses(new, old[0])
    if not fits or fits[0][0] < 1:
        return None
    pose = fits[0][1]
    first = np.array([*before[0][1], 0])
    moved = [(merge.place(c - first, pose),
              tuple(merge.place(np.array([[*o, 0.0]]) - first, pose)[0, :2])) for c, o in before]
    a, b = np.concatenate([c for c, _ in moved]), np.concatenate([c for c, _ in after])
    ceiling = merge.ceiling_of(b)
    kinds_a, kinds_b = np.full(len(a), SAME), np.full(len(b), SAME)
    for points, others, views, kinds, label in (
            (b, a, moved, kinds_b, APPEARED), (a, b, after, kinds_a, GONE)):
        views = [(_view(c, o), o) for c, o in views]
        pick = np.flatnonzero(_alone(points, others) & (points[:, 2] < ceiling - 0.15))
        pick = pick[_seen_past(points[pick], views)]
        pick = pick[_crowded(points[pick])]
        kinds[pick] = label
    cloud = np.concatenate((b, a[kinds_a == GONE]))
    kinds = np.concatenate((kinds_b, np.full((kinds_a == GONE).sum(), GONE)))
    return cloud, kinds, merge.is_sure(fits), {
        "appeared": clumps(cloud[kinds == APPEARED]), "gone": clumps(cloud[kinds == GONE])}


def clumps(points, size=0.2):
    """Group changed points into things: [(x, y, width, depth, bottom, top), ...]."""
    if not len(points):
        return []
    cells, which = np.unique(np.floor(points[:, :2] / size).astype(int), axis=0,
                             return_inverse=True)
    label = np.arange(len(cells))
    lookup = {tuple(c): k for k, c in enumerate(cells)}
    changed = True
    while changed:
        changed = False
        for k, (i, j) in enumerate(cells):
            for near in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
                m = lookup.get(near)
                if m is not None and label[m] != label[k]:
                    label[m] = label[k] = min(label[m], label[k])
                    changed = True
    group = label[which.ravel()]
    out = []
    for g in np.unique(group):
        p = points[group == g]
        if len(p) < 60:
            continue
        low, high = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        out.append(tuple(float(v) for v in (
            (low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[0] - low[0], high[1] - low[1],
            low[2], high[2])) + (len(p),))
    return [c[:6] for c in sorted(out, key=lambda c: -c[6])[:20]]
