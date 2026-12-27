"""C1 Viewer: ranging and 3D room mapping for the Slamtec RPLIDAR C1.

The window is a web page drawn by the graphics card. It is shown by Microsoft Edge
(or another browser) as a plain app window, and served by this program to this
computer only.
"""
import base64
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import page
import updates
from engine import DEMO, Engine, UserError, data_path

VERSION = "5.5"
BIGGEST_UPLOAD = 200_000_000


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, engine):
        super().__init__(("127.0.0.1", 0), Handler)
        self.engine = engine
        self.key = secrets.token_urlsafe(24)
        self.address = f"127.0.0.1:{self.server_port}"
        self.updater = updates.Updater(VERSION, data_path("update"))
        self.windows = 0
        self.last_window = None  # when the last window closed
        self.guard = threading.Lock()

    @property
    def url(self):
        return f"http://{self.address}/?k={self.key}"

    def handle_error(self, request, client_address):
        pass  # a window that closes mid-reply is normal


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def allowed(self):
        """Only our own window knows the key. The host check stops other websites."""
        self.parts = urllib.parse.urlsplit(self.path)
        self.query = dict(urllib.parse.parse_qsl(self.parts.query))
        key = self.headers.get("X-Key") or self.query.get("k", "")
        if self.headers.get("Host") == self.server.address \
                and secrets.compare_digest(key.encode(), self.server.key.encode()):
            return True
        self.reply(403, b"This page belongs to C1 Viewer. Open it from the app.", "text/plain")
        return False

    def reply(self, status, body, kind="application/json", name=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def answer(self, work):
        try:
            result = work()
        except UserError as e:
            self.reply(409, json.dumps({"error": str(e)}).encode())
        except (KeyError, TypeError, ValueError):
            self.reply(400, b'{"error": "That request didn\'t make sense."}')
        else:
            if isinstance(result, tuple):
                self.reply(200, result[1], "application/octet-stream", result[0])
            else:
                self.reply(200, result if isinstance(result, bytes)
                           else json.dumps(result).encode())

    def do_GET(self):
        if not self.allowed():
            return
        engine, path = self.server.engine, self.parts.path
        if path == "/":
            self.reply(200, page.html().replace("{{version}}", VERSION).encode(),
                       "text/html; charset=utf-8")
        elif path == "/events":
            self.events()
        elif path == "/points":
            self.answer(lambda: engine.points("clean" in self.query))
        elif path == "/room":
            self.answer(engine.room)
        elif path == "/shape":
            self.answer(lambda: engine.shape_bytes("quick" in self.query, "all" in self.query))
        elif path == "/house":
            self.answer(engine.house)
        elif path == "/walk":
            self.answer(engine.walk_points)
        elif path == "/changes":
            self.answer(engine.changes)
        elif path == "/object":
            self.answer(engine.object_bytes)
        elif path == "/notes":
            self.answer(lambda: engine.notes)
        elif path == "/export":
            self.answer(lambda: engine.export(self.query["type"], "clean" in self.query))
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        if not self.allowed():
            self.close_connection = True
            return
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 <= size <= BIGGEST_UPLOAD:
            self.close_connection = True
            self.reply(413, b'{"error": "That file is too big."}')
            return
        data, engine = self.rfile.read(size), self.server.engine
        if self.parts.path == "/open":
            if "add" in self.query:
                self.answer(lambda: engine.add_saved(data, self.query.get("name", "That file")))
                return
            self.answer(lambda: engine.open_file(
                data, self.query.get("name", "That file"), self.query.get("side")))
            return
        if self.parts.path == "/report":        # JSON size, JSON, then a JPEG of the view
            def make():
                size = int.from_bytes(data[:4], "little")
                return engine.report(json.loads(data[4:4 + size]), data[4 + size:])
            self.answer(make)
            return
        actions = {
            "/refresh": lambda q: engine.refresh(),
            "/connect": lambda q: engine.connect(str(q["port"])),
            "/disconnect": lambda q: engine.disconnect(),
            "/start": lambda q: engine.start(q["mode"], q.get("step", 3),
                                             bool(q.get("adding")), q.get("table"),
                                             q.get("passes", 1)),
            "/fill": lambda q: engine.fill(),
            "/capture": lambda q: engine.capture(), "/redo": lambda q: engine.redo(),
            "/stop": lambda q: engine.stop(), "/next": lambda q: engine.next_fit(),
            "/remove": lambda q: engine.remove_last(), "/adjust": engine.set_adjust,
            "/walk": lambda q: engine.start_walk(q.get("side")),
            "/floor": engine.change_floor, "/find": lambda q: engine.find(),
             "/walked": lambda q: engine.finish_walk(),
            "/reopen": lambda q: engine.reopen(), "/before": lambda q: engine.keep_before(),
            "/notes": engine.set_notes, "/phone": lambda q: engine.set_phone(q["topic"]),
            "/check": lambda q: engine.add_check(q["shown"], q["true"]),
            "/uncheck": lambda q: engine.clear_checks(),
            "/alert": lambda q: engine.alert(q["text"], bool(q.get("test"))),
            "/units": lambda q: engine.set_units(q["units"]),
            "/install": lambda q: self.server.updater.install(),
            "/update": lambda q: self.server.updater.update()}
        if self.parts.path in actions:
            self.answer(lambda: actions[self.parts.path](json.loads(data or b"{}")))
        else:
            self.reply(404, b"{}")

    def events(self):
        """Stream the state and every lidar turn for as long as the window is open."""
        server = self.server
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with server.guard:
            server.windows += 1
        try:
            shown, turn, place, beat = None, 0, None, time.monotonic()
            while not server.engine.closing.is_set():
                state = json.dumps({**server.engine.state(), "app": server.updater.state()})
                if state != shown:
                    shown = state
                    self.wfile.write(f"event: state\ndata: {state}\n\n".encode())
                here = server.engine.where()
                if here != place:
                    place = here
                    self.wfile.write(f"event: here\ndata: {json.dumps(here)}\n\n".encode())
                number, points = server.engine.live()
                if number and number != turn:
                    turn = number
                    self.wfile.write(b"event: turn\ndata: " + base64.b64encode(points) + b"\n\n")
                if time.monotonic() - beat > 1:  # also how we notice a closed window
                    beat = time.monotonic()
                    self.wfile.write(b": still here\n\n")
                self.wfile.flush()
                time.sleep(0.03)
        except OSError:
            pass
        finally:
            with server.guard:
                server.windows -= 1
                server.last_window = time.monotonic()


def open_window(url):
    """Show the page as an app window, or in the default browser if that fails."""
    places = [os.path.join(os.environ.get(base, ""), *path) for path in (
        ("Microsoft", "Edge", "Application", "msedge.exe"),
        ("Google", "Chrome", "Application", "chrome.exe"))
        for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    found = [p for p in places if os.path.isabs(p) and os.path.isfile(p)]
    found += [p for p in map(shutil.which, ("msedge", "google-chrome", "chromium")) if p]
    for program in found:
        try:
            subprocess.Popen([program, f"--app={url}", "--window-size=1440,900"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            continue
    webbrowser.open(url)


def selftest(server):
    """Used by the GitHub build: scan the demo room through the real server."""
    def ask(path, body=None):
        request = urllib.request.Request(
            f"http://{server.address}{path}", headers={"X-Key": server.key},
            data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(request, timeout=60) as reply:
            return reply.read()

    try:
        urllib.request.urlopen(f"http://{server.address}/", timeout=10)
        return False  # it must refuse a visitor without the key
    except urllib.error.HTTPError as e:
        if e.code != 403:
            return False
    if b"C1 Viewer" not in ask("/"):
        return False
    # The build machine is slow, and the installer has to wait for this to end.
    server.engine.detail, server.engine.thorough = 0.025, False
    ask("/connect", {"port": DEMO})
    time.sleep(1.5)
    ask("/start", {"mode": "spin"})
    time.sleep(0.5)
    ask("/capture", {})
    end = time.monotonic() + 85
    while server.engine.busy and time.monotonic() < end:
        time.sleep(0.2)
    if not (len(ask("/points")) > 100_000 and len(json.loads(ask("/room"))["walls"]) >= 4
            and ask("/export?type=glb")[:4] == b"glTF" and b"<svg" in ask("/export?type=svg")
            and b"EOF" in ask("/export?type=dxf") and len(ask("/export?type=stl")) > 5000
            and ask("/export?type=project")[:2] == b"PK"):
        return False
    ask("/walk", {})
    time.sleep(8)
    ask("/walked", {})
    end = time.monotonic() + 40
    while server.engine.busy and time.monotonic() < end:
        time.sleep(0.2)
    if not server.engine.state()["flat"]:
        return False
    ask("/find", {})
    end = time.monotonic() + 25
    while not server.engine.where() and time.monotonic() < end:
        time.sleep(0.2)
    if not server.engine.where():
        return False
    ask("/find", {})
    ask("/start", {"mode": "object"})
    time.sleep(1)
    ask("/stop", {})
    time.sleep(1)
    if "too short" not in server.engine.state()["note"]:   # a second isn't enough to see
        return False
    return len(json.loads(ask("/room"))["walls"]) >= 3


def main():
    if updates.packaged() and ("--install" in sys.argv or "--uninstall" in sys.argv):
        quiet = "--quiet" in sys.argv
        sys.exit(updates.install(VERSION, quiet) if "--install" in sys.argv
                 else updates.uninstall(quiet))
    testing = "--selftest" in sys.argv
    engine = Engine(remember=not testing)
    for path in sys.argv[1:]:                # a map that was double-clicked
        if path.lower().endswith((".c1map", ".npz")):
            try:
                with open(path, "rb") as f:
                    engine.open_file(f.read(), os.path.basename(path))
            except (OSError, UserError) as e:
                engine.say(f"Couldn't open {os.path.basename(path)}. {e}", True)
    server = Server(engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    good = True
    try:
        if testing:
            good = selftest(server)
        else:
            if "--no-window" in sys.argv:
                print(server.url, flush=True)
            else:
                open_window(server.url)
            began = time.monotonic()
            while True:
                time.sleep(0.5)
                now = time.monotonic()
                if server.updater.leaving:
                    time.sleep(1)            # long enough for the window to say so
                    break
                if server.windows:
                    continue
                # Allow for a reload, and for a browser that is slow to start.
                if now - (server.last_window or began) > (6 if server.last_window else 120):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        server.shutdown()
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
