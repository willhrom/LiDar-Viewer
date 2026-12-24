"""The 3D scan tab."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cloud
from lidar import DemoLidar
from turntable import Scan

BG, PANEL, TEXT, MUTED, WARN = "#10161c", "#1b242d", "#e8eef3", "#9fb0bf", "#ffb454"


class Tab3D(tk.Frame):
    def __init__(self, parent, get_source):
        super().__init__(parent, bg=BG)
        self.get_source = get_source
        self.scan = None
        self.seen = 0
        self.ports = {}
        self.points = self.colors = cloud.np.empty((0, 3))
        self.yaw, self.pitch, self.zoom = 30.0, 35.0, 1.0
        self.drag = None
        self.pending = False

        side = tk.Frame(self, bg=PANEL, padx=14, pady=12, width=250)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        self._label(side, "Arduino port")
        self.port = ttk.Combobox(side, state="readonly")
        self.port.pack(fill="x", pady=(2, 10))
        self._label(side, "Detail")
        self.step = ttk.Combobox(side, state="readonly", values=[
            "1° steps (finest)", "2° steps", "3° steps", "5° steps (quick test)"])
        self.step.current(1)
        self.step.pack(fill="x", pady=(2, 10))
        self.go = ttk.Button(side, text="Start scan", command=self.toggle)
        self.go.pack(fill="x")
        self.progress = ttk.Progressbar(side)
        self.progress.pack(fill="x", pady=8)
        self.note = tk.Label(side, bg=PANEL, fg=TEXT, justify="left", anchor="nw",
                             wraplength=220, height=6,
                             text="Connect the lidar, then start a scan.")
        self.note.pack(fill="x")

        self._label(side, "Adjust the result", pady=(8, 4))
        self.roll = self._number(side, "Rotate slices (°)", 0, -180, 180, 1)
        self.offset = self._number(side, "Axis offset (mm)", 0, -200, 200, 1)
        self.near = self._number(side, "Ignore within (cm)", 15, 5, 200, 5)
        self.reverse = tk.BooleanVar(value=False)
        tk.Checkbutton(side, text="Un-mirror (servo turns the other way)",
                       variable=self.reverse, command=self.rebuild, bg=PANEL, fg=TEXT,
                       selectcolor=BG, activebackground=PANEL, activeforeground=TEXT,
                       anchor="w", justify="left", wraplength=190).pack(fill="x", pady=4)
        self._label(side, "Hide the top (ceiling)", pady=(8, 0))
        self.cut = ttk.Scale(side, from_=0, to=100, command=lambda _: self.request())
        self.cut.pack(fill="x")
        self.save_btn = ttk.Button(side, text="Save 3D file (.ply)", command=self.save,
                                   state="disabled")
        self.save_btn.pack(fill="x", side="bottom")

        self.view = tk.Label(self, bg=BG, bd=0)
        self.view.place(x=250, y=0, relwidth=1, relheight=1, width=-250)
        self.hint = tk.Label(self, bg=BG, fg=MUTED, text="Drag to turn, scroll to zoom")
        self.hint.place(x=262, y=8)
        self.view.bind("<Configure>", lambda _: self.request())
        self.view.bind("<ButtonPress-1>", lambda e: setattr(self, "drag", (e.x, e.y)))
        self.view.bind("<B1-Motion>", self.on_drag)
        self.view.bind("<MouseWheel>", lambda e: self.on_zoom(e.delta))
        self.view.bind("<Button-4>", lambda e: self.on_zoom(1))
        self.view.bind("<Button-5>", lambda e: self.on_zoom(-1))

    def _label(self, parent, text, pady=0):
        tk.Label(parent, text=text, bg=PANEL, fg=MUTED, anchor="w").pack(
            fill="x", pady=pady)

    def _number(self, parent, text, value, low, high, step):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=text, bg=PANEL, fg=TEXT).pack(side="left")
        box = ttk.Spinbox(row, from_=low, to=high, increment=step, width=6,
                          command=self.rebuild)
        box.set(value)
        box.pack(side="right")
        box.bind("<Return>", lambda _: self.rebuild())
        box.bind("<FocusOut>", lambda _: self.rebuild())
        return box

    @staticmethod
    def _value(box, default):
        try:
            return float(box.get())
        except ValueError:
            return default

    def set_ports(self, ports, arduino):
        """ports: {label: device}; arduino: label of the likeliest one, or None."""
        before = self.port.get()
        self.ports = ports
        self.port["values"] = list(ports)
        self.port.set(before if before in ports else arduino or "")

    # Scanning -------------------------------------------------------------
    @property
    def busy(self):
        return bool(self.scan and self.scan.active)

    def say(self, text, warn=False):
        self.note.configure(text=text, fg=WARN if warn else TEXT)

    def toggle(self):
        if self.busy:
            self.scan.cancel()
            return
        source = self.get_source()
        if not source or source.status != "scanning":
            self.say("Connect the lidar first, using Port and Connect at the top.", True)
            return
        port = None
        if not isinstance(source, DemoLidar):
            port = self.ports.get(self.port.get())
            if not port or port == source.port:
                self.say("Pick the Arduino's port. It must be a different port from "
                         "the lidar's.", True)
                return
        self.begin(source, port, int(self.step.get().split("°")[0]))

    def begin(self, source, port, step):
        self.scan = Scan(source, port, step)
        self.seen = 0
        self.progress.configure(maximum=len(self.scan.angles), value=0)
        self.go["text"] = "Stop"
        self.say("Finding the turntable. The servo is about to move.")
        self.rebuild()
        self.scan.start()

    def cancel(self):
        if self.busy:
            self.scan.cancel(wait=True)

    def tick(self):
        scan = self.scan
        if not scan or self.go["text"] != "Stop":
            return
        state, count = scan.state, len(scan.slices)
        if count != self.seen and (count - self.seen >= 4 or not scan.active):
            self.seen = count
            self.progress["value"] = count
            self.rebuild()
        if state == "scanning":
            self.say(f"Slice {count} of {len(scan.angles)}. Keep the room still.")
        elif state in ("done", "stopped", "error"):
            self.go["text"] = "Start scan"
            self.say({"done": f"Done: {len(self.points):,} points.",
                      "stopped": f"Stopped after {count} slices.",
                      "error": scan.message}[state], state == "error")

    # Showing --------------------------------------------------------------
    def rebuild(self):
        self.points = cloud.build_cloud(
            list(self.scan.slices) if self.scan else [],
            roll=self._value(self.roll, 0), offset_mm=self._value(self.offset, 0),
            min_mm=self._value(self.near, 15) * 10, reverse=self.reverse.get())
        self.colors = cloud.height_colors(self.points[:, 2])
        self.save_btn["state"] = "normal" if len(self.points) else "disabled"
        self.request()

    def request(self):
        if not self.pending:
            self.pending = True
            self.after(15, self.draw)

    def visible(self):
        cut = float(self.cut.get()) / 100
        if not len(self.points) or cut <= 0:
            return self.points, self.colors
        z = self.points[:, 2]
        low, high = cloud.np.percentile(z, (1, 99.5))
        keep = z <= high - cut * (high - low)
        return self.points[keep], self.colors[keep]

    def draw(self):
        self.pending = False
        w, h = self.view.winfo_width(), self.view.winfo_height()
        if w < 20 or h < 20:
            return
        points, colors = self.visible()
        self.image = tk.PhotoImage(data=cloud.render(
            points, colors, w, h, self.yaw, self.pitch, self.zoom, (16, 22, 28)),
            format="PPM")
        self.view.configure(image=self.image)

    def on_drag(self, e):
        if self.drag:
            self.yaw += (e.x - self.drag[0]) * 0.4
            self.pitch = max(-89, min(89, self.pitch + (e.y - self.drag[1]) * 0.4))
        self.drag = (e.x, e.y)
        self.request()

    def on_zoom(self, direction):
        self.zoom = max(0.3, min(12, self.zoom * (1.15 if direction > 0 else 1 / 1.15)))
        self.request()

    def save(self):
        points, colors = self.points, self.colors
        path = filedialog.asksaveasfilename(
            defaultextension=".ply", initialfile="scan.ply",
            filetypes=[("PLY point cloud", "*.ply")])
        if not path:
            return
        try:
            cloud.save_ply(path, points, colors)
        except OSError as e:
            messagebox.showerror("C1 Viewer", f"Couldn't save the file.\n\n{e}")
