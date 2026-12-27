"""Everything the app does apart from the window: connecting, scanning, mapping."""
import io
import json
import math
import os
import queue
import re
import struct
import threading
import time
import traceback
import urllib.request

import numpy as np

import clean
import cloud
import compare
import laps
import locate
import merge
import plan
import progress
import refine
import report
import room
import shape
import settle
import thing
from lidar import DemoLidar, Lidar, available_ports
from turntable import SERVO, SPIN, STEP, SavedScan, SavedSteps, Scan
from walk import Walker

DEMO = "demo"
ALERTS = "https://ntfy.sh/"    # a free service that passes messages to a phone app
HERE = (0.0, 0.0, 0.0, 0.0)  # a pose: turn in degrees, then x, y, z in metres


class Placed(list):
    """A scan on the map: [cloud, pose, outline, recording]. solved: how it was moved, if known."""
    solved = None


class UserError(Exception):
    """Something the user can put right. The message is shown as it is."""


def data_path(name):
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.config")
    return os.path.join(base, "C1Viewer", name)


def write_file(path, data):
    """Write a file in one go, so that a crash can't leave half of it behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "wb") as f:
        f.write(data)
    os.replace(path + ".new", path)


def fit_checks(checks):
    """Work out (scale, offset in mm) from [[raw mm, true mm], ...]."""
    if not checks:
        return 1.0, 0.0
    raw, true = np.array(checks, float).T
    if len(checks) > 1 and np.ptp(raw) > 1000:
        scale, offset = np.polyfit(raw, true, 1)
        if 0.95 < scale < 1.05:
            return float(scale), float(offset)
    return 1.0, float((true - raw).mean())


SOLVER = 3        # the same, for scans that were spun by hand
MAPPER = 3        # goes up when walks are mapped better, so that saved ones get redrawn


class Walk:
    """A walk through the building, mapped as it happens."""

    def __init__(self, source=None, turns=None):
        self.source, self.turns = source, turns or []
        self.walker = Walker()
        self.state = "walking" if source else "working"
        self.began = time.monotonic()
        self._new, self._stop = queue.SimpleQueue(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        if source:
            source.listener = lambda *turn: self._new.put(turn)
            if isinstance(source, DemoLidar):
                source.walk(True)
        self._thread.start()

    def _run(self):
        last = None
        try:
            if self.source:
                while not self._stop.is_set():
                    try:
                        turn = self._new.get(timeout=0.1)
                    except queue.Empty:
                        if self.source.status != "scanning":
                            break
                        continue
                    self.turns.append(turn)
                    self.walker.add(turn[2], turn[1] - turn[0],
                                    turn[1] - last if last else None)
                    last = turn[1]
                self.source.listener = None
                if isinstance(self.source, DemoLidar):
                    self.source.walk(False)
            else:
                with progress.job("Drawing the walk"):
                    for i, (start, end, points) in enumerate(self.turns):
                        progress.at(0.95 * i / len(self.turns))
                        self.walker.add(points, end - start, end - last if last else None)
                        last = end
            self.state = "working"
            if len(self.walker.keys) > 1:
                with progress.job("Finishing the walk"):
                    self.walker.finish()
            self.state = "done"
        except Exception:
            self.state = "failed"
            raise

    def finish(self):
        self._stop.set()

    @property
    def active(self):
        return self.state in ("walking", "working")


class ObjectScan:
    """Watches an object turn in front of the lidar, then works out its shape."""

    def __init__(self, source=None, turns=None):
        self.source, self.turns = source, turns or []
        self.state = "recording" if source else "working"
        self.began, self.made, self.error = time.monotonic(), None, ""
        self._stop = threading.Event()
        if source:
            source.listener = lambda *turn: self.turns.append(turn)
            if isinstance(source, DemoLidar):
                source.thing(True)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        if self.source:
            while not self._stop.wait(0.05) and self.source.status == "scanning" \
                    and time.monotonic() - self.began < 300:
                pass
            self.source.listener = None
            if isinstance(self.source, DemoLidar):
                self.source.thing(False)
        self.state = "working"
        try:
            with progress.job("Building the object"):
                self.made = thing.solve(self.turns)
        except thing.ThingError as e:
            self.error = str(e)
        except (ValueError, IndexError, np.linalg.LinAlgError):
            self.error = "Couldn't make out an object. Check the setup and try again."
        self.state = "done"

    def finish(self):
        self._stop.set()


class Engine:
    def __init__(self, remember=True):
        self.lock = threading.RLock()
        self.remember = remember
        self.settings = {"units": "ft", "checks": [], "phone": "",
                         "report": {}, "storey": 2.74}
        if remember:
            try:
                with open(data_path("settings.json"), encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("units") in ("ft", "m"):
                    self.settings["units"] = saved["units"]
                self.settings["checks"] = [[float(a), float(b)] for a, b in
                                           saved.get("checks", [])][:12]
                if 2 <= float(saved.get("storey", 0)) <= 8:
                    self.settings["storey"] = float(saved["storey"])
                self.settings["phone"] = str(saved.get("phone", ""))
                if isinstance(saved.get("report"), dict):
                    self.settings["report"] = saved["report"]
            except (OSError, ValueError, AttributeError, TypeError):
                pass
        self.source = None
        self.source_error = ""
        self.ports = []
        self.scan = None
        self.finished = True         # whether the newest scan has been dealt with
        self.placed = []             # earlier scans: [[cloud, pose, outline, recording], ...]
        self.pose, self.fits, self.queue = HERE, [], []
        self.walk = None             # a walk being mapped
        # Finished walks, one per floor of the building, lowest first: {"name", "level",
        # "flat": the walk's map, "pose": (turn, x, y) in the building, "notes"}.
        self.floors, self.floor = [], 0
        self.walk_as = None          # what the walk being mapped is for
        self.finder = None           # finds the lidar on a finished map
        self.again = []               # scans from an older version, waiting to be solved again
        self.thorough = True         # follow a hand-spun scan slice by slice
        self.detail = 0.01           # metres: how fine the furniture surface is
        self._skins = (None, None)   # the same with the walls and the floor
        self._shapes = (None, None)  # the furniture surface, and which map it belongs to
        self.watching = None         # an object scan being made
        self.thing = None            # a finished object: {"made", "turns"}
        self.before = None           # an earlier map, kept to compare with
        self._notes = {"marks": [], "items": []}   # measurements and planned furniture
        self.changed = None          # the newest map and notes, waiting to be saved
        self.failed_object = None    # readings of an object scan that didn't work
        self.saved_version, self.change_time = None, 0.0
        self.last_alert = 0.0
        self.has_last = remember and os.path.isfile(data_path("last-map.c1map"))
        self.adjust = {"roll": 0.0, "offset": 0.0, "near": 15.0, "reverse": False}
        self.note, self.warn = "", False
        self.version = 0             # goes up whenever the map changes
        self.seen = 0
        self._room = None            # (version, room or error)
        self.refresh()
        self.closing = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    @property
    def flat(self):
        """The walk map of the floor being shown."""
        return self.floors[self.floor]["flat"] if self.floors else None

    @flat.setter
    def flat(self, made):
        self.floors, self.floor = [], 0
        if made:
            self.floors = [self._new_floor(made, 1, (0.0, 0.0, 0.0))]

    @property
    def notes(self):
        return self.floors[self.floor]["notes"] if self.floors else self._notes

    @notes.setter
    def notes(self, notes):
        if self.floors:
            self.floors[self.floor]["notes"] = notes
        else:
            self._notes = notes

    @staticmethod
    def _new_floor(made, level, pose, name=None, notes=None):
        usual = f"Floor {level}" if level > 0 else "Basement" if level == 0 \
            else f"Basement {1 - level}"
        return {"name": name or usual, "level": level, "flat": made, "pose": pose,
                "notes": notes or {"marks": [], "items": []}}

    # Lidar ----------------------------------------------------------------
    def refresh(self):
        found = [{"id": device, "name": text if device in text else f"{device}  {text}",
                  "kind": kind} for device, text, kind in available_ports()]
        self.ports = found + [{"id": DEMO, "name": "Demo room (no lidar needed)",
                               "kind": "demo"}]

    def connect(self, port):
        with self.lock:
            if self.source:
                self.disconnect()
            if port != DEMO and port not in [p["id"] for p in self.ports]:
                raise UserError("That port isn't there any more. Refresh the list.")
            self.source_error = ""
            self.source = DemoLidar() if port == DEMO else Lidar(port)
            self.source.port = port
            self.source.scale, self.source.offset = fit_checks(self.settings["checks"])
            self.source.start()

    def disconnect(self):
        with self.lock:
            source, self.source = self.source, None
            if self.busy and not isinstance(self.scan, (SavedScan, SavedSteps)):
                self.scan.cancel(wait=True)
            if self.walk and self.walk.source:
                self.walk.finish()
            if self.watching:
                self.watching.finish()
            self._stop_finding()
        if source:
            source.close()

    def close(self):
        self.closing.set()
        self.disconnect()
        self._autosave(now=True)

    # Scanning -------------------------------------------------------------
    @property
    def busy(self):
        return bool(self.scan and self.scan.active) or not self.finished \
            or bool(self.walk) or bool(self.watching) or bool(self.finder) \
            or bool(self.again)

    def say(self, text, warn=False):
        self.note, self.warn = text, warn

    def start(self, mode, step=3, adding=False, table=None, passes=1):
        with self.lock:
            if self.busy:
                raise UserError("A scan is already running.")
            source = self.source
            if not source or source.status != "scanning":
                raise UserError("Connect the lidar first.")
            if mode == "object":
                self.say("")
                self.failed_object = None
                self.watching = ObjectScan(source)
                return
            if mode not in (SPIN, STEP, SERVO) or step not in (1, 2, 3, 5, 10) \
                    or passes not in (1, 2):
                raise UserError("Pick how the lidar will turn.")
            port = None
            if mode == SERVO and not isinstance(source, DemoLidar):
                if not table or table in (DEMO, source.port) \
                        or table not in [p["id"] for p in self.ports]:
                    raise UserError("Pick the Arduino's port. It must be a different port "
                                    "from the lidar's.")
                port = table
            self._begin(Scan(source, port, step, mode, passes), adding)

    def fill(self):
        """Send the servo across again, stopping in between the slices it already has."""
        with self.lock:
            if self.busy:
                raise UserError("A scan is already running.")
            old = self.scan
            if not old or not old.can_fill or old.source is not self.source \
                    or self.source.status != "scanning":
                raise UserError("Finish a servo scan first, and leave the lidar where it is.")
            scan = Scan(self.source, old.port, old.step, SERVO, earlier=old)
            scan.side_mm, self.fits = old.side_mm, []
            self.scan, self.seen, self.finished = scan, 0, False
            self.say("")
            self.version += 1
            scan.start()

    def _begin(self, scan, adding):
        self.failed_object = None
        if adding:
            own = self.own_cloud()
            if len(own):
                new = Placed([own, self.pose, merge.Outline(own), self.scan.recording])
                if self._moved(self.scan):
                    new.solved = self.scan.slices, self.scan.fix, self.scan.shift
                self.placed.append(new)
        else:
            self.placed = []
        self.flat = self.thing = None
        if not adding:
            self.notes = {"marks": [], "items": []}
        self.pose, self.fits = HERE, []
        self.adjust.update(roll=0.0, offset=0.0)
        self.scan, self.seen, self.finished = scan, 0, False
        self.say(f"Opening {scan.name}" if isinstance(scan, (SavedScan, SavedSteps)) else "")
        self.version += 1
        scan.start()

    def capture(self):
        if self.scan:
            self.scan.capture()

    def redo(self):
        if self.scan:
            self.scan.redo()

    def stop(self):
        """End the scan. A spin that is being recorded is kept and worked out."""
        if self.watching:
            self.watching.finish()
        scan = self.scan
        if not scan or not scan.active:
            return
        if scan.state == "recording":
            scan.capture()
        elif scan.state != "working":
            scan.cancel()

    def _watch(self):
        while not self.closing.wait(0.05):
            try:
                self._tick()
                self._autosave()
            except Exception as e:  # keep running, and say what happened
                self.finished = True
                self.queue = []
                self.say(f"Something went wrong with that scan. ({e})", True)

    def _tick(self):
        with self.lock:
            if self.source and self.source.status == "error":
                self.source_error = self.source.message
                self.source = None
            if self.walk and not self.walk.active:
                self._walked()
            if self.finder and self.finder.status == "stopped":
                self._stop_finding()
            if self.watching and self.watching.state == "done":
                self._watched()
            scan = self.scan
            again = self.again[0] if self.again else None
        if again is not None:
            return self._solve_again(again)
        with self.lock:
            if not scan or self.finished:
                return
            if scan.active:
                every = {SPIN: 10 ** 9, STEP: 1, SERVO: 4}[scan.mode]
                if scan.version - self.seen >= every:
                    self.seen = scan.version
                    self.version += 1
                return
            state = scan.state
            straight = self._settle(scan) if scan.mode != SPIN else None
            if scan.roll is not None:
                self.adjust.update(roll=round(scan.roll, 1), offset=round(scan.axis_mm))
        # Fitting takes a few seconds, so it runs without holding the lock.
        with progress.job("Working out the scan"):
            fixed = self._refine(scan) if scan.slices else None
        with self.lock:
            if fixed:
                scan.fix, scan.shift, scan.found = fixed
                self.adjust.update(roll=scan.found[0], offset=scan.found[1])
            self.version += 1
        text, warn = "", False
        if state == "error":
            text, warn = scan.message, True
        elif state == "stopped":
            text = f"Stopped after {len(scan.slices)} slices." if scan.slices else "Stopped."
        else:
            text = "Scan finished."
            if scan.passes > 1:
                text = f"Scan finished, with {len(scan.slices)} slices from {scan.passes} passes."
            if scan.mode == SPIN:
                text = f"Scan finished. One circle took {scan.circle:.0f} seconds."
                if scan.uneven:
                    text += " The speed changed a lot, so the shape may be off."
                    warn = True
            elif straight and scan.mode == SERVO and straight["sweep"] < 0.94 \
                    and max(a for a, _ in scan.asked) > 170:
                text += (f" Your servo turned about {straight['turned']:.0f}° "
                        "instead of 180°, so a slice of the room is missing on two sides. To "
                        "fill it in, turn the whole stand a quarter turn and add another scan.")
            if self.placed:
                self.say("Lining it up with your other scans")
                with progress.job("Lining the scans up"):
                    text, warn = self._fit()
                    if not warn and self._unite():
                        text += " They've been matched up closely."
        with self.lock:
            self.version += 1
            self.say(text, warn)
            if self.queue and state == "done":
                self._begin(self.queue.pop(0), adding=True)
            else:
                self.queue = []
                self.finished = True

    # Walking --------------------------------------------------------------
    def start_walk(self, side=None):
        """side: None for a new map, or "above" or "below" to add a floor to this one."""
        with self.lock:
            if self.busy:
                raise UserError("A scan is already running.")
            if not self.source or self.source.status != "scanning":
                raise UserError("Connect the lidar first.")
            self.say("")
            self.walk_as = self._level(side)
            self.walk = Walk(self.source)

    def _level(self, side):
        if side is None:
            return None
        if side not in ("above", "below") or not self.floors:
            raise UserError("Map a first floor before adding another one.")
        levels = [f["level"] for f in self.floors]
        return {"level": max(levels) + 1 if side == "above" else min(levels) - 1}

    def finish_walk(self):
        if self.walk:
            self.walk.finish()

    def _walked(self):
        walk, self.walk = self.walk, None
        walker = walk.walker
        if walk.state == "failed" or len(walker.keys) < 4:
            self.say("That walk was too short to make a map.", True)
            return
        made = {"scans": walker.scans(), "cells": walker.walls(),
                "open": walker.open_floor(), "surface": walker.surface(),
                "path": np.array(walker.path)[:, :2], "turns": walk.turns}
        what, self.walk_as = self.walk_as, None
        if what and "redraw" in what:             # a map from an older version
            f = self.floors[what["redraw"]]
            if len(self.floors) > 1 and len(f["flat"]["cells"]):
                f["pose"] = self._line_up(made, [f])       # over where it was before
            f["flat"] = made
            self.version += 1
            if not self._redraw(what["then"]):
                self.say("Map opened, and drawn again with this version's better mapping.")
            return
        self.scan, self.placed, self.pose, self.fits, self.thing = None, [], HERE, [], None
        if what:
            self._add_floor(made, what["level"])
        else:
            self.flat, self.notes = made, {"marks": [], "items": []}
        self.say(f"Walk mapped. You walked for {len(walker.path) / 10:.0f} seconds"
                 + (", and the path met itself again, which makes the map more accurate."
                    if walker.loops else ". Next time, end where you started: it makes the "
                    "map more accurate."))
        self.version += 1

    def _redraw(self, waiting):
        """Map the next floor again from its own readings. False when none are left."""
        for k, i in enumerate(waiting):
            if self.floors[i]["flat"]["turns"]:
                self.walk_as = {"redraw": i, "then": waiting[k + 1:]}
                self.walk = Walk(turns=self.floors[i]["flat"]["turns"])
                return True
        return False

    def _line_up(self, made, others):
        house = np.concatenate([self._in_house(f["flat"]["cells"], f["pose"]) for f in others])
        return locate.line_up(made["cells"], house)

    @staticmethod
    def _in_house(points, pose):
        c, s = np.cos(np.radians(pose[0])), np.sin(np.radians(pose[0]))
        return np.column_stack((points[:, 0] * c - points[:, 1] * s + pose[1],
                                points[:, 0] * s + points[:, 1] * c + pose[2]))

    def _add_floor(self, made, level, name=None, notes=None):
        beside = min(self.floors, key=lambda f: abs(f["level"] - level))
        new = self._new_floor(made, level, self._line_up(made, [beside]), name, notes)
        self.floors = sorted([*self.floors, new], key=lambda f: f["level"])
        self.floor = self.floors.index(new)
        self.version += 1

    def change_floor(self, change):
        """Show, rename, move or remove a floor."""
        with self.lock:
            if self.walk or not self.floors:
                raise UserError("Wait for the walk to finish first.")
            f = self.floors[self.floor]
            if "show" in change:
                k = int(change["show"])
                if not 0 <= k < len(self.floors):
                    raise UserError("That floor isn't there any more.")
                self.floor = k
            elif "name" in change:
                f["name"] = str(change["name"]).strip()[:24] or f["name"]
            elif "move" in change:
                dx, dy = (max(-5.0, min(5.0, float(v))) for v in change["move"])
                f["pose"] = (f["pose"][0], f["pose"][1] + dx, f["pose"][2] + dy)
            elif "turn" in change:              # about the middle of the floor
                turn = float(change["turn"])
                if turn not in (90, -90, 180):
                    raise UserError("Floors turn by quarter turns.")
                middle = f["flat"]["cells"].mean(axis=0)[None]
                was = self._in_house(middle, f["pose"])[0]
                now = self._in_house(middle, ((f["pose"][0] + turn) % 360, 0, 0))[0]
                f["pose"] = ((f["pose"][0] + turn) % 360, *(float(v) for v in was - now))
            elif "height" in change:
                height = float(change["height"])
                if not 2 <= height <= 8:
                    raise UserError("Floors are between 6' 7\" and 26 feet apart.")
                self.settings["storey"] = height
                self._save_settings()
            elif change.get("remove") and len(self.floors) > 1:
                self._idle()
                self.floors.remove(f)
                self.floor = max(0, self.floor - 1)
            self.version += 1

    def house(self):
        """Every floor's solid model and where it stands."""
        with self.lock:
            floors = list(self.floors)
        out = []
        for f in floors:
            made = self._solid(f["flat"])
            if isinstance(made, Exception):
                continue
            out.append({"name": f["name"], "pose": f["pose"], "room": made,
                        "z": (f["level"] - 1) * self.settings["storey"]})
        return out

    # Finding the lidar on a map ---------------------------------------------
    def find(self):
        with self.lock:
            if self.finder:
                self._stop_finding()
                return
            if self.busy:
                raise UserError("Wait for the scan to finish first.")
            if not self.source or self.source.status != "scanning":
                raise UserError("Connect the lidar first.")
            if not self.floors:
                raise UserError("Map a floor by walking first, or open a saved walk.")
            self.say("")
            self.finder = locate.Finder([f["flat"]["surface"] for f in self.floors], self.source)
            if isinstance(self.source, DemoLidar):
                self.source.walk(True)

    def _stop_finding(self):
        if self.finder:
            self.finder.stop()
            self.finder = None
            if isinstance(self.source, DemoLidar):
                self.source.walk(False)

    def where(self):
        """Where the lidar is on the map: [floor, x, y, heading], or None."""
        finder = self.finder
        place = finder and finder.where()
        if place and place[0] != self.floor and place[0] < len(self.floors):
            with self.lock:                     # it went up or down the stairs
                self.floor = place[0]
                self.version += 1
        return place

    def _watched(self):
        job, self.watching = self.watching, None
        if not job.made:
            # Keep the readings, so that they can still be saved and looked into.
            self.failed_object = job.turns
            self.say(job.error, True)
            return
        self.scan, self.placed, self.pose, self.fits = None, [], HERE, []
        self.flat, self.notes = None, {"marks": [], "items": []}
        self.thing = {"made": job.made, "turns": job.turns}
        self.failed_object = None
        circles = job.made["circles"]
        self.say(f"Object scanned from {circles} full {'circle' if circles == 1 else 'circles'}."
                 + (" More circles make it smoother." if circles < 4 else ""))
        self.version += 1

    def object_bytes(self):
        if not self.thing:
            raise UserError("Scan an object first.")
        return thing.window_bytes(self.thing["made"])

    def walk_points(self):
        """The map so far as bytes: counts of wall points and path points, then both."""
        walk = self.walk
        if not walk:
            return struct.pack("<II3f", 0, 0, 0, 0, 0)
        w = walk.walker
        walls, path = w.walls() if w.keys else np.empty((0, 2)), np.array(w.path[::2])
        path = path[:, :2] if len(path) else np.empty((0, 2))
        return struct.pack("<II3f", len(walls), len(path), *w.pose) \
            + walls.astype("<f4").tobytes() + path.astype("<f4").tobytes()

    # Projects -------------------------------------------------------------
    def project(self):
        """The whole map as one file."""
        with self.lock:
            entries = [(c, p, r) for c, p, _, r in self.placed]
            own = self.own_cloud()
            if len(own):
                entries.append((own, self.pose, self.scan.recording))
            steps, kind = self._newest_recording()
            floors, notes, item = list(self.floors), self.notes, self.thing
        if not entries and not floors and not item:
            raise UserError("There's no map to save yet.")
        arrays = {}
        if item:
            arrays["object"] = np.frombuffer(
                cloud.recording_bytes(item["turns"], "object"), np.uint8)
        for k, (c, _, record) in enumerate(entries):
            arrays[f"cloud{k}"] = c.astype(np.float32)
            if record:
                arrays[f"record{k}"] = np.frombuffer(cloud.recording_bytes(record), np.uint8)
        if kind in (STEP, SERVO) and steps:
            arrays["steps"] = np.frombuffer(cloud.recording_bytes(steps, kind), np.uint8)
        for n, floor in enumerate(floors):
            flat, tag = floor["flat"], f"floor{n}_" if n else ""
            for name in ("path", "cells", "open", "surface"):
                arrays[tag + name] = np.asarray(flat[name], np.float32)
            for k, (c, _) in enumerate(flat["scans"]):
                arrays[f"{tag}flat{k}"] = np.asarray(c, np.float32)
            if flat["turns"]:
                arrays[tag + "walk"] = np.frombuffer(
                    cloud.recording_bytes(flat["turns"], "walk"), np.uint8)
        meta = {"format": 1, "mapper": MAPPER, "solver": SOLVER, "poses": [p for _, p, _ in entries],
                "notes": floors[0]["notes"] if floors else notes,
                "origins": [o for _, o in floors[0]["flat"]["scans"]] if floors else [],
                "floors": [{"name": f["name"], "level": f["level"], "pose": f["pose"],
                            "notes": f["notes"], "origins": [o for _, o in f["flat"]["scans"]]}
                           for f in floors]}
        out = io.BytesIO()
        np.savez_compressed(out, meta=json.dumps(meta), **arrays)
        return out.getvalue()

    def open_project(self, data, side=None):
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                placed = []
                for k, pose in enumerate(meta["poses"]):
                    c = f[f"cloud{k}"].astype(float).reshape(-1, 3)
                    record = cloud.load_recording(f[f"record{k}"].tobytes())[0] \
                        if f"record{k}" in f.files else []
                    placed.append(Placed([c, tuple(float(v) for v in pose), merge.Outline(c),
                                          record]))
                def saved(tag, origins):
                    def table(name, wide):
                        return f[tag + name].astype(float).reshape(-1, wide) \
                            if tag + name in f.files else np.empty((0, wide))
                    return {"scans": [(table(f"flat{k}", 2), (float(o[0]), float(o[1])))
                                      for k, o in enumerate(origins)],
                            "path": table("path", 2), "cells": table("cells", 2),
                            "open": table("open", 3), "surface": table("surface", 4),
                            "turns": cloud.load_recording(f[tag + "walk"].tobytes())[0]
                            if tag + "walk" in f.files else []}
                floors = []
                if meta["origins"]:
                    listed = meta.get("floors") or [{"name": "Floor 1", "level": 1, "pose": (0, 0, 0),
                                                     "notes": meta["notes"],
                                                     "origins": meta["origins"]}]
                    for n, one in enumerate(listed):
                        floors.append(self._new_floor(
                            saved(f"floor{n}_" if n else "", one["origins"]), int(one["level"]),
                            tuple(float(v) for v in one["pose"]), str(one["name"])[:24],
                            self._clean_notes(one["notes"])))
                notes = self._clean_notes(meta["notes"])
                item = None
                if "object" in f.files:
                    turns = cloud.load_recording(f["object"].tobytes())[0]
                    item = {"made": thing.solve(turns), "turns": turns}
        except Exception:  # a damaged or unrelated file can fail in many ways
            raise UserError("That isn't a C1 Viewer map.") from None
        with self.lock:
            self._idle()
            self.scan, self.placed, self.pose, self.fits = None, placed, HERE, []
            old = meta.get("mapper", 0) < MAPPER
            if side and floors and self.floors:       # as more floors of this building
                first = len(self.floors)
                for f in floors:
                    self._add_floor(f["flat"], self._level(side)["level"], None, f["notes"])
                self.version += 1
                self.say("Floor added." if first < len(self.floors) else "Map opened.")
                new = [k for k, f in enumerate(self.floors) if any(f["flat"] is g["flat"] for g in floors)]
                if old and self._redraw(new):
                    self.say("")
                return
            self.flat, self.notes, self.thing = None, notes, item
            self.floors = floors
            self.version += 1
            self.say("Map opened.")
            if meta.get("solver", 0) < SOLVER:
                self.again = [k for k, p in enumerate(placed) if p[3]]
                if self.again:
                    self.say("Map opened. Solving its scans again to make them sharper.")
            if old:
                self._redraw(list(range(len(floors))))

    def reopen(self):
        try:
            with open(data_path("last-map.c1map"), "rb") as f:
                data = f.read()
        except OSError:
            raise UserError("The last map is gone.") from None
        self.open_project(data)

    def _autosave(self, now=False):
        """Keep the newest map on disk, a moment after it stops changing."""
        key = (self.version, json.dumps([f["notes"] for f in self.floors] or self._notes)) \
            if self.remember else None
        if not self.remember or self.busy or key == self.saved_version \
                or not (self.placed or self.flat or self.thing or self.scan and self.scan.slices):
            return
        if key != self.changed:
            self.changed, self.change_time = key, time.monotonic()
            if not now:
                return
        if now or time.monotonic() - self.change_time > 2:
            self.saved_version = key
            try:
                write_file(data_path("last-map.c1map"), self.project())
                self.has_last = True
            except (OSError, UserError):
                pass

    @staticmethod
    def _clean_notes(notes):
        """Keep only what the window can have written."""
        def number(v):
            v = float(v)
            if not math.isfinite(v) or abs(v) > 1000:
                raise ValueError
            return v
        marks = [{"kind": m["kind"], "points": [[number(v) for v in p[:3]] for p in m["points"]]}
                 for m in notes.get("marks", [])[:200]
                 if m["kind"] in ("distance", "height", "angle", "area")]
        items = [{"name": str(i["name"])[:40], **{k: number(i[k]) for k in
                                                  ("x", "y", "w", "d", "h", "turn")}}
                 for i in notes.get("items", [])[:100]]
        return {"marks": marks, "items": items}

    def set_notes(self, notes):
        self.notes = self._clean_notes(notes)

    # Comparing --------------------------------------------------------------
    def keep_before(self):
        with self.lock:
            self._idle()
            if self.flat or self.thing:
                raise UserError("Comparing needs 3D room scans.")
            scans = self.scans()
            if not scans:
                raise UserError("Finish a scan first.")
            self.before = scans
            self.say("Kept as the before map. Now start a new scan, or open another map.")

    def changes(self):
        """What changed since the before map, as bytes: JSON size, JSON, xyz, kinds."""
        if not self.before:
            raise UserError("Keep a map as the before map first.")
        after = self.scans()
        if self.flat or self.thing or not after:
            raise UserError("Finish a new 3D scan to compare with.")
        found = compare.changes(self.before, after)
        if not found:
            raise UserError("These two maps don't seem to show the same place.")
        points, kinds, sure, clumps = found
        text = json.dumps({"sure": sure, "count": len(points), **clumps}).encode()
        text += b" " * (-len(text) % 4)
        return struct.pack("<I", len(text)) + text + points.astype("<f4").tobytes() \
            + kinds.astype("u1").tobytes()

    # Accuracy and alerts ----------------------------------------------------
    def add_check(self, shown, true):
        """Learn from one distance measured with a tape. Both are in metres."""
        shown, true = float(shown) * 1000, float(true) * 1000
        with self.lock:
            scale, offset = fit_checks(self.settings["checks"])
            raw = (shown - offset) / scale
            if not (150 < true < 12000 and 100 < raw < 13000):
                raise UserError("Check a distance between 6 inches and 39 feet.")
            if abs(raw - true) > max(100, 0.08 * true):
                raise UserError("Those are too far apart to be a sensor error. Check that the "
                                "tape goes to the same spot as the beam.")
            self.settings["checks"] = (self.settings["checks"] + [[raw, true]])[-12:]
            self._apply_checks()

    def clear_checks(self):
        with self.lock:
            self.settings["checks"] = []
            self._apply_checks()

    def _apply_checks(self):
        if self.source:
            self.source.scale, self.source.offset = fit_checks(self.settings["checks"])
        self._save_settings()

    def _accuracy(self):
        checks = self.settings["checks"]
        if not checks:
            return None
        scale, offset = fit_checks(checks)
        raw, true = np.array(checks).T
        return {"count": len(checks), "scale": scale, "offset": offset,
                "before": float(np.sqrt(((raw - true) ** 2).mean())),
                "after": float(np.sqrt(((raw * scale + offset - true) ** 2).mean()))}

    def set_phone(self, topic):
        topic = str(topic).strip()
        if topic and not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", topic):
            raise UserError("Use 8 to 64 letters, digits, - or _ for the topic.")
        self.settings["phone"] = topic
        self._save_settings()

    def alert(self, text, test=False):
        """Pass a short message to the phone, at most once every 30 seconds."""
        topic = self.settings["phone"]
        if not topic or not test and time.monotonic() - self.last_alert < 30:
            return {"sent": False}
        self.last_alert = time.monotonic()
        try:
            urllib.request.urlopen(urllib.request.Request(
                ALERTS + topic, data=str(text)[:200].encode(),
                headers={"Title": "C1 Viewer"}), timeout=10).close()
        except OSError:
            raise UserError("Couldn't reach the phone alert service.") from None
        return {"sent": True}

    def _settle(self, scan):
        """Straighten a stepped scan: up, the servo's real travel, and level."""
        if not scan.slices:
            return None
        scan.asked = list(scan.slices)
        found = settle.settle(scan.asked, measured=scan.mode == STEP)
        if found:
            scan.slices, scan.side_mm = found["slices"], float(found["side"])
            self.adjust.update(roll=round(float(found["roll"]), 1),
                               offset=round(float(found["axis"])))
            scan.found_roll, scan.level = self.adjust["roll"], None
            scan.level = settle.level(self.own_cloud())
        return found

    @staticmethod
    def _follow(scan, first):
        """Work out how a hand-spun scan really moved, slice by slice: (fix, motion) or None."""
        plain = np.zeros(len(scan.slices))
        was = refine.crispness(refine.rebuild(scan.slices, first, plain))
        try:
            slices, tilt, fix = laps.level(scan.slices, first)
            turned = np.ptp([float(np.mean(t)) for t, _ in slices])
            with progress.span(0.01, 0.12):
                found = refine.solve(slices, fix, knots=int(min(40, max(14, turned / 11))), stiff=0.6)
            shift = plain
            if found and abs(found[0][1]) < 8 and np.abs(found[0][5:]).max() < 8:
                fix, shift = found[:2]
            with progress.span(0.12, 0.4):
                shift = refine.straighten(slices, fix, shift)
            with progress.span(0.4, 0.58):
                _, shift = refine.follow(slices, fix, shift, 0.1)
            with progress.span(0.58, 0.97):
                slices, fix, motion = laps.solve(scan.slices, tilt, fix, shift)
        except (room.RoomError, np.linalg.LinAlgError):
            return None
        now = refine.crispness(refine.rebuild(slices, fix, motion))
        if not (np.isfinite(motion).all() and abs(fix[1]) < 8 and np.abs(fix[5:]).max() < 8
                and now[0] < 1.02 * was[0] and now[1] > 0.95 * was[1]):
            return None
        scan.slices, scan.uneven = slices, False
        return fix, motion

    def _solve_again(self, k):
        """Rebuild a saved scan from its raw readings, turned the way it was before."""
        old, record = self.placed[k][0], self.placed[k][3]
        new = solved = None
        try:
            scan = SavedScan(record, "")
            scan._work_out(record)
            with progress.job("Sharpening this map" if len(self.again) == 1 else
                              f"Sharpening this map, {len(self.again)} scans to go"):
                fixed = self._refine(scan, {"roll": round(scan.roll, 1),
                                            "offset": round(scan.axis_mm)})
            if fixed:
                new = refine.rebuild(scan.slices, fixed[0], fixed[1])
                turned = shape.face_like(new, old)
                solved = self._faced(scan.slices, *fixed[:2], new, turned)
                new = turned
        except Exception:                    # then the saved points stay as they are
            traceback.print_exc()
        with self.lock:
            last = len(self.again) == 1
            if k < len(self.placed) and self.placed[k][0] is old and new is not None:
                self.placed[k][0], self.placed[k][2] = new, merge.Outline(new)
                self.placed[k].solved = solved
        if last and len(self.placed) > 1:
            with progress.job("Lining the scans up"):
                self._unite()
        with self.lock:
            self.again = self.again[1:]
            self.version += 1
            if not self.again:
                self.say("Map opened and sharpened. Save map keeps the sharper version.")

    @staticmethod
    def _faced(slices, fix, motion, was, now):
        """The motion of a scan whose points were turned from was to now, or None."""
        dot, cross = (was[:, :2] * now[:, :2]).sum(), (was[:, 0] * now[:, 1] - was[:, 1] * now[:, 0]).sum()
        if np.ndim(motion) != 2 or np.hypot(dot, cross) < 0.99 * (was[:, :2] ** 2).sum():
            return None                        # not solved slice by slice, or mirrored
        a, out = np.arctan2(cross, dot), motion.copy()
        x, y = motion[:, laps.X], motion[:, laps.Y]
        out[:, laps.TURN] += np.degrees(a)
        out[:, laps.X], out[:, laps.Y] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        # The axis leans towards the room, so its lean turns along.
        fix = np.array(fix, float)
        fix[5], fix[6] = fix[5] * np.cos(a) + fix[6] * np.sin(a), fix[6] * np.cos(a) - fix[5] * np.sin(a)
        return slices, fix, out

    def _moved(self, scan):
        """Whether a scan was solved slice by slice, and not changed by hand since."""
        a = self.adjust
        return getattr(scan, "fix", None) is not None and np.ndim(scan.shift) == 2 \
            and not a["reverse"] and (a["roll"], a["offset"]) == tuple(scan.found)

    def _unite(self):
        """Let scans from different spots correct each other, so that they agree closely."""
        with self.lock:
            items = [p for p in self.placed]
            own = self.scan if self.scan and self.scan.slices else None
            if own:
                cloud_ = self.own_cloud()
                new = Placed([cloud_, self.pose, None, []])
                new.solved = (own.slices, own.fix, own.shift) if self._moved(own) else None
                items.append(new)
        done = False
        if len(items) < 2:
            return done
        world = [merge.place(i[0], i[1]) for i in items]
        for k in progress.steps(range(len(items) - 1, -1, -1)):          # the newest first
            item = items[k]
            if not item.solved:
                continue
            rest = np.concatenate([w for j, w in enumerate(world) if j != k])
            slices, fix, motion = item.solved
            try:
                fix, motion = laps.join(slices, fix, motion, merge.unplace(rest, item[1]))
                points = refine.rebuild(slices, fix, motion)
            except (room.RoomError, np.linalg.LinAlgError):
                continue
            moved = merge.place(points, item[1])
            if not np.isfinite(points).all() or abs(fix[1]) > 8 \
                    or merge.shared(moved, rest) < merge.shared(world[k], rest):
                continue
            world[k], done = moved, True
            with self.lock:
                item.solved = slices, fix, motion
                if own and k == len(items) - 1:
                    own.fix, own.shift = fix, motion
                    own.found = self.adjust["roll"], self.adjust["offset"]
                else:
                    item[0], item[2] = points, merge.Outline(points)
        return done

    def _refine(self, scan, adjust=None):
        """Work out exactly how the lidar sat on its stand, from the room's own surfaces."""
        a = adjust or self.adjust
        tip = getattr(scan, "level", None)
        tip = np.eye(3) if tip is None else tip
        first = [a["roll"], 0.0, a["offset"] / 1000, scan.side_mm / 1000, 0.0,
                 float(np.degrees(-tip[1, 2])), float(np.degrees(tip[0, 2]))]
        turned = np.ptp([float(np.mean(t)) for t, _ in scan.slices]) if len(scan.slices) > 11 else 0
        if turned < 60:
            return None
        found = self._follow(scan, first) if scan.mode == SPIN and self.thorough else None
        if found:
            fix = found[0]
            return *found, (round(float(fix[0]), 1), round(float(fix[2]) * 1000))
        try:
            found = refine.solve(scan.slices, first, knots=int(min(40, max(14, turned / 11))),
                                 stiff=0.3 if scan.mode == STEP else 0.6)
        except (room.RoomError, np.linalg.LinAlgError):
            found = None
        if found:
            fix, shift, before, after = found
            if after > 0.95 * before or abs(fix[1]) > 8 or np.abs(fix[5:]).max() > 8 \
                    or np.abs(shift).max() > 20:
                found = None
        if not found:
            return None
        fix, shift = found[:2]
        return fix, shift, (round(float(fix[0]), 1), round(float(fix[2]) * 1000))

    # Map ------------------------------------------------------------------
    def own_cloud(self):
        """The newest scan by itself, with the lidar at the origin."""
        if not self.scan:
            return np.empty((0, 3))
        a = self.adjust
        if getattr(self.scan, "fix", None) is not None:
            fix = np.array(self.scan.fix)          # with any change made by hand on top
            fix[0] += a["roll"] - self.scan.found[0]
            fix[2] += (a["offset"] - self.scan.found[1]) / 1000
            points = refine.rebuild(self.scan.slices, fix, self.scan.shift, a["near"] / 100)
            return points * [-1, 1, 1] if a["reverse"] else points
        points = cloud.build_cloud(
            list(self.scan.slices), roll=a["roll"], offset_mm=a["offset"],
            min_mm=a["near"] * 10, side_mm=self.scan.side_mm)
        # The leveling belongs to the tilt that was found, not to one set by hand.
        if getattr(self.scan, "level", None) is not None and a["roll"] == self.scan.found_roll:
            points = points @ self.scan.level.T
        return points * [-1, 1, 1] if a["reverse"] else points

    def _fit(self):
        own = self.own_cloud()
        if not len(own):
            return "That scan was empty.", True
        fits = merge.find_poses([(o, p) for _, p, o, _ in self.placed], merge.Outline(own))
        if not fits:
            return ("Couldn't place this scan. Remove it, then scan again closer to the "
                    "last spot."), True
        self.fits, self.pose = fits, fits[0][1]
        if merge.is_sure(fits):
            return f"Added. The map now has {len(self.placed) + 1} scans.", False
        return ("Not sure this scan is in the right place. If it looks wrong, try the next "
                "fit."), True

    def _idle(self):
        if self.busy:
            raise UserError("Wait for the scan to finish first.")

    def next_fit(self):
        with self.lock:
            self._idle()
            if len(self.fits) > 1:
                self.fits.append(self.fits.pop(0))
                self.pose = self.fits[0][1]
                self.version += 1
                self.say("Moved to the next best place.")

    def remove_last(self):
        with self.lock:
            self._idle()
            if self.scan:
                self.scan = None
            elif self.placed:
                self.placed.pop()
            self.pose, self.fits = HERE, []
            if self.placed:
                self.say(f"Removed. Scans left on the map: {len(self.placed)}.")
            else:
                self.say("Removed.")
            self.version += 1

    def set_adjust(self, changes):
        limits = {"roll": 180, "offset": 200, "near": 200}
        with self.lock:
            self._idle()
            for key, limit in limits.items():
                if key in changes:
                    value = float(changes[key])
                    if not abs(value) <= limit:
                        raise UserError(f"Use a number between -{limit} and {limit}.")
                    self.adjust[key] = value
            if "reverse" in changes and bool(changes["reverse"]) != self.adjust["reverse"]:
                self.adjust["reverse"] = bool(changes["reverse"])

                def flip(p):
                    return (-p[0], -p[1], p[2], p[3])
                for item in self.placed:
                    item[0] = item[0] * [-1, 1, 1]
                    item[1], item[2] = flip(item[1]), merge.Outline(item[0])
                self.pose = flip(self.pose)
                self.fits = [(s, flip(p)) for s, p in self.fits]
            self.version += 1

    def set_units(self, units):
        if units not in ("ft", "m"):
            raise UserError("Units are ft or m.")
        self.settings["units"] = units
        self._save_settings()

    def _save_settings(self):
        if self.remember:
            try:
                write_file(data_path("settings.json"), json.dumps(self.settings).encode())
            except OSError:
                pass

    def scans(self):
        """Every scan on the map: [(cloud, (x, y)), ...]."""
        with self.lock:
            if self.thing:
                return [(self.thing["made"]["points"], (0.0, 0.0))]
            if self.flat:
                return [(np.column_stack((c, np.zeros(len(c)))), o)
                        for c, o in self.flat["scans"]]
            out = [(merge.place(c, p), p[1:3]) for c, p, _, _ in self.placed]
            own = self.own_cloud()
            if len(own):
                out.append((merge.place(own, self.pose), self.pose[1:3]))
            return out

    def _scans3(self):
        """Every 3D scan with its lidar's position, without anything that moved."""
        with self.lock:
            each = [(c, p) for c, p, _, _ in self.placed]
            own = self.own_cloud()
            if len(own):
                each.append((own, self.pose))
        return [(merge.place(shape.steady(c), p), p[1:4]) for c, p in each]

    def shape(self, quick=False):
        """The real shapes in the room: (points, triangles). quick: rougher, in a second."""
        if self.flat or self.thing or self.busy:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint32)
        key, made = self._shapes
        if quick and key != self.version:
            return shape.furniture(self._scans3(), self.room(), 0.025)
        if key != self.version:
            key = self.version
            with progress.job("Building the furniture"):
                made = shape.furniture(self._scans3(), self.room(), self.detail)
            self._shapes = key, made
        return made

    def skin(self):
        """The whole room as it was scanned, walls and all: (points, triangles)."""
        if self.flat or self.thing or self.busy:
            raise UserError("Finish a 3D scan first.")
        key, made = self._skins
        if key != self.version:
            key = self.version
            with progress.job("Building the mesh"):
                made = shape.furniture(self._scans3(), self.room(), max(self.detail, 0.015), True)
            self._skins = key, made
        return made

    def shape_bytes(self, quick=False, whole=False):
        """For the window: two counts, then the points, then the triangles."""
        points, faces = self.skin() if whole else self.shape(quick)
        return np.array([len(points), len(faces)], np.uint32).tobytes() + points.tobytes() \
            + faces.astype(np.uint32).tobytes()

    def add_saved(self, data, name):
        """Add the 3D scans of a saved map to this one, as if they had just been made."""
        if self.flat or self.thing or not (self.placed or self.scan and self.scan.slices):
            raise UserError("Open or make a 3D map first, then add another scan to it.")
        if not name.lower().endswith(".c1map"):
            return self.open_file(data, name)
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                records = [cloud.load_recording(f[f"record{k}"].tobytes())
                           for k in range(len(json.loads(str(f["meta"]))["poses"]))
                           if f"record{k}" in f.files]
        except Exception:  # a damaged or unrelated file can fail in many ways
            raise UserError("That isn't a C1 Viewer map.") from None
        records = [turns for turns, kind in records if kind == SPIN]
        if not records:
            raise UserError("That map has no hand-spun 3D scan to add.")
        with self.lock:
            for turns in records:
                scan = SavedScan(turns, name)
                if self.busy:
                    self.queue.append(scan)
                else:
                    self._begin(scan, adding=True)

    def open_file(self, data, name, side=None):
        if side:
            self._level(side)                # complains if there's nothing to add to
        if name.lower().endswith(".c1map"):
            return self.open_project(data, side)
        try:
            turns, kind = cloud.load_recording(data)
        except Exception:  # a damaged or unrelated file can fail in many ways
            raise UserError(f"{name} isn't a C1 Viewer recording.") from None
        with self.lock:
            if kind == "object":
                self._idle()
                self.watching = ObjectScan(turns=turns)
                return
            if kind == "walk":
                self._idle()
                self.walk_as = self._level(side)
                self.walk = Walk(turns=turns)
                return
            scan = SavedSteps(turns, name, kind) if kind in (STEP, SERVO) \
                else SavedScan(turns, name)
            if self.busy:
                self.queue.append(scan)
            else:
                self._begin(scan, adding=True)

    # For the window ---------------------------------------------------------
    def state(self):
        with self.lock:
            s, scan = self.source, self.scan
            shown = None
            if scan and not self.finished:
                shown = {"mode": scan.mode, "state": scan.state, "count": len(scan.slices),
                         "total": len(scan.angles) + len(scan.earlier), "target": scan.target,
                         "pace": scan.pace, "turns": len(scan.recording), "saved": isinstance(scan, (SavedScan, SavedSteps)),
                         "elapsed": round(time.monotonic() - scan.started, 1)
                         if scan.state == "recording" else 0}
            has_scan = bool(scan and scan.slices)
            walking, walker = self.walk, self.walk.walker if self.walk else None
            walk = walking and {
                "state": walking.state, "version": walker.version, "far": round(walker.far, 1),
                "lost": walker.lost > 5, "loops": walker.loops,
                "elapsed": round(time.monotonic() - walking.began)}
            return {
                "ports": self.ports, "units": self.settings["units"],
                "source": {"port": s.port, "status": s.status, "info": s.info} if s else None,
                "sourceError": self.source_error, "scan": shown, "note": self.note,
                "warn": self.warn, "map": self.version, "adjust": self.adjust,
                "scans": 1 if self.flat or self.thing else len(self.placed) + has_scan,
                "fits": len(self.fits), "walk": walk, "flat": bool(self.flat),
                "failed": bool(self.failed_object), "object": bool(self.thing), "watching": self.watching and {
                    "state": self.watching.state, "saved": not self.watching.source,
                    "elapsed": round(time.monotonic() - self.watching.began, 1)},
                "canRemove": bool(has_scan or self.placed) and not self.busy,
                "floors": [{"name": f["name"], "level": f["level"]} for f in self.floors],
                "floor": self.floor, "storey": self.settings["storey"],
                "find": self.finder and {"status": self.finder.status,
                                         "floor": self.finder.floor},
                "solving": bool(self.again), "jobs": progress.jobs(),
                "canAdjust": has_scan, "canFill": bool(scan and self.finished and scan.can_fill
                                                          and s is scan.source), "before": bool(self.before), "reopen": self.has_last,
                "accuracy": self._accuracy(), "phone": self.settings["phone"],
                "report": self.settings["report"],
                "raw": not self.busy and bool(self._newest_recording()[0])}

    def _newest_recording(self):
        """The turns of the newest scan or walk, and which it is."""
        if self.failed_object:
            return self.failed_object, "object"
        if self.thing:
            return self.thing["turns"], "object"
        if self.flat:
            return self.flat["turns"], "walk"
        if self.scan and self.scan.recording:
            return self.scan.recording, "spin"
        if self.scan and getattr(self.scan, "asked", None):
            return [(float(a), float(a), p) for a, p in self.scan.asked], self.scan.mode
        return (self.placed[-1][3] if self.placed else []), "spin"

    def live(self):
        """The newest turn: (number, bytes), as uint16 pairs of angle * 64 and mm."""
        s = self.source
        if not s or s.status != "scanning" or not s.turns:
            return 0, b""
        a = np.asarray(s.latest, float).reshape(-1, 2)
        return s.turns, np.column_stack((a[:, 0] % 360 * 64, np.minimum(a[:, 1], 65535))) \
            .astype("<u2").tobytes()

    def clean_points(self):
        """The map's dots, tidied up. Needs 3D room scans."""
        if self.flat or self.thing:
            raise UserError("Clean dots need a 3D room scan.")
        scans = self.scans()
        if not scans:
            raise UserError("Finish a scan first.")
        try:
            made = self.room()
        except UserError:
            made = None                  # still worth cleaning without walls to go by
        return clean.clean(scans, made)

    def points(self, tidy=False):
        """The map as bytes: scan count, each scan's size and position, then xyz."""
        scans = self.scans()
        if tidy and scans:
            scans = [(self.clean_points(), scans[0][1])]
        head = struct.pack("<I", len(scans))
        for c, (x, y) in scans:
            head += struct.pack("<Iff", len(c), x, y)
        return head + b"".join(c.astype("<f4").tobytes() for c, _ in scans)

    def room(self):
        """The solid room, remembered until the map changes."""
        with self.lock:
            if self.thing:
                raise UserError("This is an object, not a room.")
            version, known = self.version, self._room
        if not known or known[0] != version:
            try:
                scans = [] if self.flat else [(c, o[:2]) for c, o in self._scans3()]
                if not scans and not self.flat:
                    raise room.RoomError("Finish a scan first.")
                made = self._solid(self.flat) if self.flat else room.build(scans)
                if isinstance(made, Exception):
                    raise made
                if not self.flat:
                    made["area"] = room.floor_area(made)
                    made["boxes"] = room.wall_boxes(made)
            except room.RoomError as e:
                made = e
            known = self._room = (version, made)
        if isinstance(known[1], Exception):
            raise UserError(str(known[1]))
        return known[1]

    @staticmethod
    def _solid(flat):
        """A walk's solid model, worked out once. Returns the error if it can't be."""
        if "made" not in flat:
            try:
                made = room.build_flat(flat["scans"],
                                       cells=flat["cells"] if len(flat["cells"]) else None,
                                       open_floor=flat["open"], path=flat["path"])
                made["area"] = room.floor_area(made)
                made["boxes"] = room.wall_boxes(made)
            except room.RoomError as e:
                made = e
            flat["made"] = made
        return flat["made"]

    def report(self, choices, picture=None):
        """Make the PDF report. The choices are remembered for next time."""
        metric = self.settings["units"] == "m"

        def number(name, usual, low, high):
            text = str(choices.get(name, "")).strip().lstrip("$")
            try:
                value = float(text) if text else usual
            except ValueError:
                value = math.nan
            if not low <= value <= high:
                raise UserError(f"Check the {words[name]}. Use a number from {low:g} to {high:g}.")
            return value
        words = {"coats": "number of coats", "spread": "paint coverage",
                 "waste": "flooring waste", "paintPrice": "paint price",
                 "floorPrice": "flooring price"}
        options = {"title": str(choices.get("title", "")).strip()[:48] or "My room",
                   "coats": int(number("coats", 2, 1, 5)),
                   "spread": number("spread", 8.6 if metric else 350, 1, 1000),
                   "waste": number("waste", 10, 0, 50),
                   "paintPrice": number("paintPrice", 0, 0, 10000),
                   "floorPrice": number("floorPrice", 0, 0, 10000)}
        items = [(i["x"], i["y"], i["w"], i["d"], i["turn"], i["name"])
                 for i in self.notes["items"]]
        data = report.make(self.room(), items, self.notes["marks"], self.settings["units"],
                           options, picture)
        self.settings["report"] = {k: str(choices.get(k, ""))[:48] for k in
                                   ("title", "coats", "waste")}
        self._save_settings()
        return "room-report.pdf", data

    def export(self, kind, tidy=False):
        """Return (file name, bytes)."""
        if kind == "npz":
            turns, what = self._newest_recording()
            if not turns:
                raise UserError("There's no recording to save. Finish a scan "
                                "first.")
            return f"{what if what in ('walk', 'object') else 'recording'}.npz", \
                cloud.recording_bytes(turns, what)
        if kind == "project":
            return "my-place.c1map", self.project()
        if self.thing and kind == "stl":
            return "object.stl", thing.stl_bytes(self.thing["made"]["surface"])
        if self.thing and kind == "glb":
            tri = thing.mesh(self.thing["made"]["surface"]).reshape(-1, 3)
            return "object.glb", room.glb_bytes([("Object", (0.82, 0.76, 0.66), tri)])
        if kind == "stl":
            scale, data = room.stl_bytes(self.room())
            return f"room-1to{scale}.stl", data
        items = [(i["x"], i["y"], i["w"], i["d"], i["turn"], i["name"])
                 for i in self.notes["items"]]
        if kind == "dxf":
            return "floor-plan.dxf", plan.dxf(self.room(), self.settings["units"], items) \
                .encode("ascii", "replace")
        if kind == "glb" and len(self.floors) > 1:
            parts = []
            for f in self.house():
                for name, color, tri in room.meshes(f["room"]):
                    tri = np.column_stack((self._in_house(tri, f["pose"]), tri[:, 2] + f["z"]))
                    parts.append((f"{f['name']} {name.lower()}", color, tri.astype(np.float32)))
            return "house.glb", room.glb_bytes(parts)
        if kind == "skin":
            points, faces = self.skin()
            return "room-mesh.glb", room.glb_bytes(
                [("Room", room.THINGS, points[faces].reshape(-1, 3))])
        if kind == "glb":
            parts = room.meshes(self.room())
            points, faces = self.shape()
            if len(faces):
                parts = [p for p in parts if p[0] != "Furniture"] \
                    + [("Furniture", room.THINGS, points[faces].reshape(-1, 3))]
            return "room.glb", room.glb_bytes(parts)
        if kind == "svg":
            return "floor-plan.svg", plan.draw(
                self.room(), self.settings["units"], items).encode()
        if kind == "ply":
            scans = self.scans()
            if not scans:
                raise UserError("Finish a scan first.")
            if tidy:
                points = self.clean_points()
                return "scan-clean.ply", cloud.ply_bytes(points,
                                                         cloud.height_colors(points[:, 2]))
            points = np.concatenate([c for c, _ in scans])
            return "scan.ply", cloud.ply_bytes(points, cloud.height_colors(points[:, 2]))
        raise UserError("Unknown file type.")
