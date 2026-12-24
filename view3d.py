"""The 3D scan tab."""
import math
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cloud
from lidar import DemoLidar
from turntable import SERVO, SPIN, STEP, Scan

BG, PANEL, TEXT, MUTED, WARN = "#10161c", "#1b242d", "#e8eef3", "#9fb0bf", "#ffb454"
METHODS = {"Spin it smoothly by hand": SPIN, "Turn by hand, step by step": STEP,
           "Arduino and servo": SERVO}


class Tab3D(tk.Frame):
    def __init__(self, parent, get_source):
        super().__init__(parent, bg=BG)
        self.get_source = get_source
        self.scan = None
        self.seen = 0
        self.space_down = False
        self.roll_found = False
        self.ports = {}
        self.points = self.colors = cloud.np.empty((0, 3))
        self.yaw, self.pitch, self.zoom = 30.0, 35.0, 1.0
        self.drag = None
        self.pending = False

        # Fonts grow with the Windows display scale, so the panel has to as well.
        self.ui = ui = max(1.0, self.winfo_fpixels("1i") / 96)
        wide = int(260 * ui)
        side = tk.Frame(self, bg=PANEL, padx=14, pady=8, width=wide)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.save_btn = ttk.Button(side, text="Save 3D file (.ply)", command=self.save,
                                   state="disabled")
        self.save_btn.pack(fill="x", side="bottom", pady=(6, 0))

        self._label(side, "How will the lidar turn?")
        self.method = ttk.Combobox(side, state="readonly", values=list(METHODS))
        self.method.current(0)
        self.method.bind("<<ComboboxSelected>>", lambda _: self.on_method())
        self.method.pack(fill="x", pady=(2, 6))
        slot = tk.Frame(side, bg=PANEL)  # shows the Arduino port only when needed
        slot.pack(fill="x")
        tk.Frame(slot, bg=PANEL, height=1).pack()
        self.port_row = tk.Frame(slot, bg=PANEL)
        self._label(self.port_row, "Arduino port")
        self.port = ttk.Combobox(self.port_row, state="readonly")
        self.port.pack(fill="x", pady=(2, 6))
        self._label(side, "Detail")
        self.step = ttk.Combobox(side, state="readonly", values=[
            "1° steps (180 slices)", "2° steps (90 slices)", "3° steps (60 slices)",
            "5° steps (36 slices)", "10° steps (18 slices)"])
        self.step.current(2)
        self.step.pack(fill="x", pady=(2, 8))
        self.go = ttk.Button(side, text="Start scan", command=self.toggle)
        self.go.pack(fill="x")
        slot = tk.Frame(side, bg=PANEL)
        slot.pack(fill="x")
        tk.Frame(slot, bg=PANEL, height=1).pack()
        self.hand_row = tk.Frame(slot, bg=PANEL)
        self.big = tk.Label(self.hand_row, bg=PANEL, fg=WARN,
                            font=("TkDefaultFont", 20, "bold"))
        self.big.pack(fill="x", pady=(6, 2))
        self.capture_btn = ttk.Button(self.hand_row, text="Capture (Space)",
                                      command=self.capture)
        self.capture_btn.pack(side="left", fill="x", expand=True)
        self.redo_btn = ttk.Button(self.hand_row, text="Redo last", command=self.redo)
        self.on_method()
        self.progress = ttk.Progressbar(side)
        self.progress.pack(fill="x", pady=6)
        self.note = tk.Label(side, bg=PANEL, fg=TEXT, justify="left", anchor="nw",
                             wraplength=int(228 * ui), height=5,
                             text="Connect the lidar, then start a scan.")
        self.note.pack(fill="x")

        self._label(side, "Adjust the result", pady=(4, 2))
        self.roll = self._number(side, "Rotate slices (°)", 0, -180, 180, 1)
        self.offset = self._number(side, "Axis offset (mm)", 0, -200, 200, 1)
        self.near = self._number(side, "Ignore within (cm)", 15, 5, 200, 5)
        self.reverse = tk.BooleanVar(value=False)
        tk.Checkbutton(side, text="Un-mirror the room",
                       variable=self.reverse, command=self.rebuild, bg=PANEL, fg=TEXT,
                       selectcolor=BG, activebackground=PANEL, activeforeground=TEXT,
                       anchor="w", justify="left", wraplength=int(195 * ui)).pack(fill="x", pady=2)
        self._label(side, "Hide the top (ceiling)", pady=(4, 0))
        self.cut = ttk.Scale(side, from_=0, to=100, command=lambda _: self.request())
        self.cut.pack(fill="x")

        self.dial = tk.Canvas(self, width=int(170 * ui), height=int(170 * ui), bg=PANEL,
                              highlightthickness=0)
        self.view = tk.Label(self, bg=BG, bd=0)
        self.view.place(x=wide, y=0, relwidth=1, relheight=1, width=-wide)
        self.hint = tk.Label(self, bg=BG, fg=MUTED, text="Drag to turn, scroll to zoom")
        self.hint.place(x=wide + 12, y=8)
        self.view.bind("<Configure>", lambda _: self.request())
        self.view.bind("<ButtonPress-1>", self.on_press)
        self.view.bind("<KeyPress-space>", lambda _: setattr(self, "space_down", True))
        self.view.bind("<KeyRelease-space>", self.on_space)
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

    def on_method(self):
        mode = METHODS[self.method.get()]
        if mode == SERVO:
            self.port_row.pack(fill="x")
        else:
            self.port_row.pack_forget()
        self.step["state"] = "disabled" if mode == SPIN else "readonly"
        if mode == SPIN:
            self.redo_btn.pack_forget()
        else:
            self.redo_btn.pack(side="left", padx=(6, 0))

    def capture(self):
        if self.busy:
            self.scan.capture()
        self.view.focus_set()

    def redo(self):
        if self.busy:
            self.scan.redo()
        self.view.focus_set()

    def on_space(self, _):
        # Acting on release means that holding the key captures only once.
        if self.space_down:
            self.space_down = False
            self.capture()

    def toggle(self):
        if self.busy:
            self.scan.cancel()
            return
        source = self.get_source()
        if not source or source.status != "scanning":
            self.say("Connect the lidar first, using Port and Connect at the top.", True)
            return
        port, mode = None, METHODS[self.method.get()]
        if mode == SERVO and not isinstance(source, DemoLidar):
            port = self.ports.get(self.port.get())
            if not port or port == source.port:
                self.say("Pick the Arduino's port. It must be a different port from "
                         "the lidar's.", True)
                return
        self.begin(source, port, int(self.step.get().split("°")[0]), mode)

    def begin(self, source, port, step, mode=SERVO):
        self.scan = Scan(source, port, step, mode)
        self.seen = 0
        if mode == SPIN and self.roll_found:
            self.roll.set(0)  # it belonged to the last spin
        self.progress.configure(
            maximum=self.scan.pace if mode == SPIN else len(self.scan.angles), value=0)
        self.go["text"] = "Stop"
        self.method["state"] = self.step["state"] = "disabled"
        if mode != SERVO:
            self.hand_row.pack(fill="x")
            self.note["height"] = 3
            self.view.focus_set()
        else:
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
        version = scan.version
        every = {SPIN: 15, STEP: 1, SERVO: 4}[scan.mode]
        if version - self.seen >= every or version != self.seen and not scan.active:
            if scan.mode == STEP and scan.active:
                self.bell()
            self.seen = version
            if scan.mode != SPIN:
                self.progress["value"] = count
            if not scan.active and scan.roll is not None:
                self.roll.set(f"{scan.roll:.1f}")
                self.roll_found = True
            self.rebuild()
        if scan.mode == SPIN and scan.active:
            self.show_spin(scan)
        elif scan.mode == STEP and scan.active:
            ready = state == "waiting"
            self.capture_btn["state"] = "normal" if ready else "disabled"
            self.redo_btn["state"] = "normal" if ready and count else "disabled"
            self.big["text"] = f"Turn to {scan.target}°" if ready else "Hold still..."
            self.say(f"{count} of {len(scan.angles)} done. " + (
                "Turn the lidar to this mark, let go, then press Space." if ready
                else "Capturing. Don't touch the lidar until you hear the beep."))
        elif state == "scanning":
            self.say(f"Slice {count} of {len(scan.angles)}. Keep the room still.")
        elif state in ("done", "stopped", "error"):
            self.go["text"] = "Start scan"
            self.hand_row.pack_forget()
            self.dial.place_forget()
            self.note["height"] = 5
            self.method["state"] = self.step["state"] = "readonly"
            self.on_method()
            done = f"Done: {len(self.points):,} points."
            if scan.mode == SPIN and state == "done":
                self.bell()
                done += f" One circle took {scan.circle:.0f} seconds."
                if scan.uneven:
                    done += (" The speed changed a lot, so the shape may be off. "
                             "Try again more evenly.")
            self.say({"done": done,
                      "stopped": f"Stopped after {count} slices.",
                      "error": scan.message}[state], state == "error" or scan.uneven)

    def show_spin(self, scan):
        """Guide the user through a spin scan."""
        if scan.state == "waiting":
            self.capture_btn.configure(text="Start recording (Space)", state="normal")
            self.big["text"] = "Start spinning"
            self.say("Get the lidar turning slowly and evenly, then press Space.")
        elif scan.state == "recording":
            spent = time.monotonic() - scan.started
            self.capture_btn.configure(text="Finish (Space)", state="normal")
            self.big["text"] = f"{spent:.0f} s"
            self.progress["value"] = min(spent, scan.pace)
            self.say("Keep pace with the dial. Go a little past one full circle, "
                     "then press Space.")
            self.draw_dial(spent / scan.pace)
        elif scan.state == "working":
            self.capture_btn["state"] = "disabled"
            self.big["text"] = "Working..."
            self.say("Finding out how fast it was turning.")

    def draw_dial(self, circles):
        c, size = self.dial, int(self.dial["width"])
        self.dial.place(relx=1, x=-14, y=14, anchor="ne")
        tk.Misc.lift(self.dial)  # above the 3D picture
        c.delete("all")
        mid, r = size / 2, size * 0.40
        c.create_oval(mid - r, mid - r, mid + r, mid + r, outline=MUTED, width=2)
        c.create_line(mid, mid - r - 6, mid, mid - r + 10, fill=TEXT, width=3)
        a = -2 * math.pi * circles  # counterclockwise, like the lidar
        c.create_line(mid, mid, mid + r * math.sin(a), mid - r * math.cos(a),
                      fill=WARN, width=5, arrow="last", arrowshape=(16, 18, 7))
        if circles >= 1:
            c.create_text(mid, mid + r * 0.5, text="Finish soon", fill=TEXT)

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

    def on_press(self, e):
        self.drag = (e.x, e.y)
        self.view.focus_set()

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
