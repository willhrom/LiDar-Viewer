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
import urllib.request

import numpy as np

import clean
import cloud
import compare
import merge
import plan
import report
import room
import settle
import thing
from lidar import DemoLidar, Lidar, available_ports
from turntable import SERVO, SPIN, STEP, SavedScan, SavedSteps, Scan
from walk import Walker

DEMO = "demo"
ALERTS = "https://ntfy.sh/"    # a free service that passes messages to a phone app
HERE = (0.0, 0.0, 0.0, 0.0)  # a pose: turn in degrees, then x, y, z in metres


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
                    self.walker.add(turn[2], turn[1] - turn[0])
                self.source.listener = None
                if isinstance(self.source, DemoLidar):
                    self.source.walk(False)
            else:
                for start, end, points in self.turns:
                    self.walker.add(points, end - start)
            self.state = "working"
            if len(self.walker.keys) > 1:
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
                         "report": {}}
        if remember:
            try:
                with open(data_path("settings.json"), encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("units") in ("ft", "m"):
                    self.settings["units"] = saved["units"]
                self.settings["checks"] = [[float(a), float(b)] for a, b in
                                           saved.get("checks", [])][:12]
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
        self.flat = None             # a finished walk map: {"scans", "path", "turns"}
        self.watching = None         # an object scan being made
        self.thing = None            # a finished object: {"made", "turns"}
        self.before = None           # an earlier map, kept to compare with
        self.notes = {"marks": [], "items": []}   # measurements and planned furniture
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
            or bool(self.walk) or bool(self.watching)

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
                self.placed.append([own, self.pose, merge.Outline(own),
                                    self.scan.recording if self.scan else []])
        else:
            self.placed = []
            self.notes = {"marks": [], "items": []}
        self.flat = self.thing = None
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
            if self.watching and self.watching.state == "done":
                self._watched()
            scan = self.scan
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
            self.version += 1
        # Fitting takes a second or two, so it runs without holding the lock.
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
                text, warn = self._fit()
        with self.lock:
            self.version += 1
            self.say(text, warn)
            if self.queue and state == "done":
                self._begin(self.queue.pop(0), adding=True)
            else:
                self.queue = []
                self.finished = True

    # Walking --------------------------------------------------------------
    def start_walk(self):
        with self.lock:
            if self.busy:
                raise UserError("A scan is already running.")
            if not self.source or self.source.status != "scanning":
                raise UserError("Connect the lidar first.")
            self.say("")
            self.walk = Walk(self.source)

    def finish_walk(self):
        if self.walk:
            self.walk.finish()

    def _walked(self):
        walk, self.walk = self.walk, None
        walker = walk.walker
        if walk.state == "failed" or len(walker.keys) < 4:
            self.say("That walk was too short to make a map.", True)
            return
        self.scan, self.placed, self.pose, self.fits = None, [], HERE, []
        self.notes, self.thing = {"marks": [], "items": []}, None
        self.flat = {"scans": walker.scans(), "cells": walker.walls(),
                     "open": walker.open_floor(),
                     "path": np.array(walker.path)[:, :2],
                     "turns": walk.turns}
        self.say(f"Walk mapped. You walked for {len(walker.path) / 10:.0f} seconds"
                 + (", and the path met itself again, which makes the map more accurate."
                    if walker.loops else ". Next time, end where you started: it makes the "
                    "map more accurate."))
        self.version += 1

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
            flat, notes, item = self.flat, self.notes, self.thing
        if not entries and not flat and not item:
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
        if flat:
            arrays["path"] = np.asarray(flat["path"], np.float32)
            arrays["cells"] = np.asarray(flat["cells"], np.float32)
            arrays["open"] = np.asarray(flat["open"], np.float32)
            for k, (c, _) in enumerate(flat["scans"]):
                arrays[f"flat{k}"] = np.asarray(c, np.float32)
            if flat["turns"]:
                arrays["walk"] = np.frombuffer(
                    cloud.recording_bytes(flat["turns"], "walk"), np.uint8)
        meta = {"format": 1, "poses": [p for _, p, _ in entries], "notes": notes,
                "origins": [o for _, o in flat["scans"]] if flat else []}
        out = io.BytesIO()
        np.savez_compressed(out, meta=json.dumps(meta), **arrays)
        return out.getvalue()

    def open_project(self, data):
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                placed = []
                for k, pose in enumerate(meta["poses"]):
                    c = f[f"cloud{k}"].astype(float).reshape(-1, 3)
                    record = cloud.load_recording(f[f"record{k}"].tobytes())[0] \
                        if f"record{k}" in f.files else []
                    placed.append([c, tuple(float(v) for v in pose), merge.Outline(c), record])
                flat = None
                if meta["origins"]:
                    flat = {"scans": [(f[f"flat{k}"].astype(float).reshape(-1, 2),
                                       (float(o[0]), float(o[1])))
                                      for k, o in enumerate(meta["origins"])],
                            "path": f["path"].astype(float).reshape(-1, 2),
                            "cells": f["cells"].astype(float).reshape(-1, 2)
                            if "cells" in f.files else None,
                            "open": f["open"].astype(float).reshape(-1, 3)
                            if "open" in f.files else None,
                            "turns": cloud.load_recording(f["walk"].tobytes())[0]
                            if "walk" in f.files else []}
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
            self.flat, self.notes, self.thing = flat, notes, item
            self.version += 1
            self.say("Map opened.")
            if flat and flat["open"] is None and flat["turns"]:
                # Made by an older version. Draw it again from its readings.
                self.flat = None
                self.walk = Walk(turns=flat["turns"])

    def reopen(self):
        try:
            with open(data_path("last-map.c1map"), "rb") as f:
                data = f.read()
        except OSError:
            raise UserError("The last map is gone.") from None
        self.open_project(data)

    def _autosave(self, now=False):
        """Keep the newest map on disk, a moment after it stops changing."""
        key = (self.version, json.dumps(self.notes)) if self.remember else None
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

    # Map ------------------------------------------------------------------
    def own_cloud(self):
        """The newest scan by itself, with the lidar at the origin."""
        if not self.scan:
            return np.empty((0, 3))
        a = self.adjust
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

    def open_file(self, data, name):
        if name.lower().endswith(".c1map"):
            return self.open_project(data)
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
                         "pace": scan.pace, "saved": isinstance(scan, (SavedScan, SavedSteps)),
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
                scans = self.scans()
                if not scans:
                    raise room.RoomError("Finish a scan first.")
                flat = self.flat
                made = room.build_flat(flat["scans"], cells=flat["cells"],
                                       open_floor=flat["open"], path=flat["path"]) \
                    if flat else room.build(scans)
                made["area"] = room.floor_area(made)
                made["boxes"] = room.wall_boxes(made)
                if self.flat:
                    made["path"] = np.round(self.flat["path"][::3], 3).tolist()
            except room.RoomError as e:
                made = e
            known = self._room = (version, made)
        if isinstance(known[1], Exception):
            raise UserError(str(known[1]))
        return known[1]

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
        if kind == "glb":
            return "room.glb", room.glb_bytes(room.meshes(self.room()))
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
