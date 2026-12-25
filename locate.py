"""Finds where the lidar is on a map that was walked before, and follows it live."""
import queue
import threading
import time

import numpy as np

import track
from walk import Walker, between, join, moved, turned

CELL, SIZE = 0.10, 512           # the coarse search grid: 51 m across


def undo(pose):
    return between(pose, np.zeros(3))


class Drift(Walker):
    """Follows the movement only. Keeps the last few spots, so it can run all day."""

    def _close_loop(self):
        if len(self.keys) > 140:
            self.keys, self.square, self.links = self.keys[-60:], self.square[-60:], []
            del self.path[:-10]
            for n, k in enumerate(self.keys):
                k[2] = min(n, len(self.path) - 1)
            self.keys[-1][2] = len(self.path) - 1
            self.rebuild()


class Floor:
    """One floor's walls, ready to be matched. surface: rows of (x, y, facing x, y)."""

    def __init__(self, surface):
        self.points, self.facing = surface[:, :2], surface[:, 2:]
        self.middle = (self.points.min(axis=0) + self.points.max(axis=0)) / 2
        self.near, self.center = None, None
        self.target = np.conj(np.fft.rfft2(self._paint(self.points - self.middle, True)))

    @staticmethod
    def _paint(p, soft=False):
        g = np.zeros((SIZE, SIZE))
        ij = np.floor(p / CELL).astype(int) + SIZE // 2
        ok = ((ij > 0) & (ij < SIZE - 1)).all(axis=1)
        g[ij[ok, 0], ij[ok, 1]] = 1
        if soft:
            for axis in (0, 1):
                g = g * 0.5 + (np.roll(g, 1, axis) + np.roll(g, -1, axis)) * 0.25
        return g

    def around(self, place):
        if self.center is None or np.hypot(*(place[:2] - self.center)) > 3:
            self.center = np.array(place[:2], float)
            self.near = track.Surfaces(self.points, self.facing, self.center)
        return self.near

    def search(self, here, faces, count=6):
        """The likeliest spots for a view, wherever it is: [(share, pose), ...]."""
        rough = []
        for angle in np.radians(np.arange(0, 360, 4.0)):
            q = turned(here, angle)
            match = np.fft.irfft2(np.conj(np.fft.rfft2(self._paint(q)) * self.target),
                                  (SIZE, SIZE))
            for _ in range(3):
                i, j = np.unravel_index(int(match.argmax()), match.shape)
                rough.append((match[i, j], angle, i, j))
                match[np.ix_(np.arange(i - 5, i + 6) % SIZE, np.arange(j - 5, j + 6) % SIZE)] = 0
        rough.sort(key=lambda r: -r[0])
        found = []
        for _, angle, i, j in rough[:40]:
            spot = np.array([(i + SIZE // 2) % SIZE - SIZE // 2,
                             (j + SIZE // 2) % SIZE - SIZE // 2]) * CELL + self.middle
            walls = track.Surfaces(self.points, self.facing, spot)
            pose, share, _ = track.fit(walls, here, faces, (*spot, angle), gate=0.35, prior=None)
            if all(np.hypot(*(pose - f[1])[:2]) > 0.4 or abs(np.sin((pose[2] - f[1][2]) / 2)) > 0.1
                   for f in found):
                found.append((share, pose))
        found.sort(key=lambda f: -f[0])
        return found[:count]


class Finder:
    """Runs while the lidar is carried around. The window polls state()."""

    def __init__(self, floors, source=None):
        self.floors = [Floor(f) if len(f) > 50 else None for f in floors]
        self.walker, self.source = Drift(), source
        self.link = None             # where the walk's own start sits on the map
        self.floor, self.pose, self.share = 0, None, 0.0
        self.status, self.turns, self.poor, self.last = "looking", 0, 0, None
        self._new, self._stop = queue.SimpleQueue(), threading.Event()
        if source:
            source.listener = lambda *turn: self._new.put(turn)
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            while not self._stop.is_set() and self.source.status == "scanning":
                try:
                    turn = self._new.get(timeout=0.1)
                    while self._new.qsize() > 5:     # fell behind while searching
                        turn = self._new.get()
                except queue.Empty:
                    continue
                self.take(*turn)
        finally:
            self.status = "stopped"
            if self.source.listener and not self._stop.is_set():
                self.source.listener = None

    def stop(self):
        self._stop.set()
        self.source.listener = None

    def take(self, start, end, points):
        known = self.walker.add(points, end - start, end - self.last if self.last else None)
        self.last = end
        self.turns += 1
        if not known or len(self.walker.keys) < 2:
            return
        if self.link is None:
            if self.turns % 12 == 0:
                self._look()
        else:
            self._follow()

    def _view(self, spots=30):
        """What was seen lately, as if all of it had been seen from here."""
        keys, here = self.walker.keys[-spots:], self.walker.pose
        p = np.concatenate([moved(k[4], between(here, k[0])) for k in keys])
        n = np.concatenate([turned(k[5], between(here, k[0])[2]) for k in keys])
        cells = np.floor(p / 0.05).astype(np.int64) @ np.array([100003, 1])
        _, first = np.unique(cells, return_index=True)
        return p[first], n[first]

    def _look(self):
        here, faces = self._view()
        if len(here) < 80:
            return
        found = sorted(((share, k, pose) for k, f in enumerate(self.floors) if f
                        for share, pose in f.search(here, faces)), key=lambda f: -f[0])
        self.share = found[0][0] if found else 0.0
        # Rooms can look alike, so wait for a place that fits clearly better than the rest.
        if found and found[0][0] > 0.6 and (
                len(found) == 1 or found[1][0] < found[0][0] - 0.12):
            _, self.floor, self.pose = found[0]
            self.link = join(self.pose, undo(self.walker.pose))
            self.status, self.poor = "found", 0
        else:
            self.status = "looking" if self.pose is None else "lost"

    def _follow(self):
        guess = join(self.link, self.walker.pose)
        key = self.walker.latest
        pose, share, _ = track.fit(self.floors[self.floor].around(guess), *key, guess, gate=0.3,
                                   prior=track.PRIOR * 0.5)
        if share > 0.4:
            self.link = join(pose, undo(self.walker.pose))
            self.pose, self.poor = pose, 0
        else:
            self.pose, self.poor = guess, self.poor + 1
        self.share = 0.9 * self.share + 0.1 * share
        if self.poor > 40:                 # 4 seconds of not fitting: another floor, perhaps
            self.link, self.status = None, "lost"

    def where(self):
        """(floor, x, y, heading) or None."""
        return None if self.pose is None or self.link is None else \
            (self.floor, *(round(float(v), 3) for v in self.pose))


def line_up(cells, others):
    """Where a new floor fits over another: (turn, x, y). Both already run squarely."""
    mid = others.mean(axis=0)
    target = np.conj(np.fft.rfft2(sum(np.roll(Floor._paint(others - mid), (a, b), (0, 1))
                                      for a in (-1, 0, 1) for b in (-1, 0, 1))))
    best = None
    for turn in (0, 90, 180, 270):
        q = turned(cells, np.radians(turn))
        shift = q.mean(axis=0)
        match = np.fft.irfft2(np.conj(np.fft.rfft2(Floor._paint(q - shift)) * target), (SIZE, SIZE))
        i, j = np.unravel_index(int(match.argmax()), match.shape)
        if best is None or match[i, j] > best[0]:
            best = match[i, j], turn, \
                ((i + SIZE // 2) % SIZE - SIZE // 2) * CELL + mid[0] - shift[0], \
                ((j + SIZE // 2) % SIZE - SIZE // 2) * CELL + mid[1] - shift[1]
    return tuple(float(v) for v in best[1:])
