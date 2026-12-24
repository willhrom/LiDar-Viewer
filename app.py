"""C1 Viewer: a live 360-degree view for the Slamtec RPLIDAR C1."""
import csv
import math
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from lidar import DemoLidar, Lidar, available_ports
from turntable import SPIN
from view3d import Tab3D

BG, PANEL, GRID = "#10161c", "#1b242d", "#2f3d4a"
TEXT, MUTED, DOT, NEAR = "#e8eef3", "#9fb0bf", "#4fd1c5", "#ffb454"
VERSION = "2.1"
DEMO = "Demo (no lidar needed)"
RANGES = (1, 2, 4, 6, 8, 12)


class App:
    def __init__(self, root):
        self.root = root
        self.source = None
        self.points = []
        self.drawn_turn = -1
        self.dots = []
        self.ports = {}
        self.mouse = None

        root.title(f"C1 Viewer {VERSION}")
        root.configure(bg=BG)
        ui = max(1.0, root.winfo_fpixels("1i") / 96)  # Windows display scale
        w = min(int(1100 * ui), root.winfo_screenwidth() - 40)
        h = min(int(860 * ui), root.winfo_screenheight() - 110)
        root.geometry(f"{w}x{h}+20+10")
        root.minsize(min(w, int(820 * ui)), min(h, int(660 * ui)))
        root.protocol("WM_DELETE_WINDOW", self.quit)

        bar = tk.Frame(root, bg=PANEL, padx=12, pady=10)
        bar.pack(fill="x")
        tk.Label(bar, text="Port", bg=PANEL, fg=TEXT).pack(side="left")
        self.port = ttk.Combobox(bar, state="readonly", width=38)
        self.port.pack(side="left", padx=(6, 6))
        self.refresh_btn = ttk.Button(bar, text="Refresh", command=self.refresh)
        self.refresh_btn.pack(side="left")
        self.connect_btn = ttk.Button(bar, text="Connect", command=self.toggle)
        self.connect_btn.pack(side="left", padx=6)

        self.status = tk.Label(root, bg=PANEL, fg=TEXT, anchor="w", justify="left",
                               padx=12, pady=8)
        self.status.pack(side="bottom", fill="x")
        self.status.bind("<Configure>", lambda e: self.status.configure(
            wraplength=max(200, e.width - 24)))
        ttk.Style(root).configure("TNotebook.Tab", padding=(22, 8),
                                  font=("TkDefaultFont", 13, "bold"))
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True)
        live = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(live, text="Live view")
        self.tab3d = Tab3D(self.tabs, lambda: self.source)
        self.tabs.add(self.tab3d, text="3D room scan")

        bar = tk.Frame(live, bg=BG, padx=12, pady=8)
        bar.pack(fill="x")
        self.save_btn = ttk.Button(bar, text="Save CSV", command=self.save,
                                   state="disabled")
        self.save_btn.pack(side="right")
        self.range = ttk.Combobox(bar, state="readonly", width=5,
                                  values=[f"{r} m" for r in RANGES])
        self.range.set("6 m")
        self.range.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        self.range.pack(side="right", padx=(6, 12))
        tk.Label(bar, text="Range", bg=BG, fg=TEXT).pack(side="right")

        self.canvas = tk.Canvas(live, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.redraw())
        self.canvas.bind("<Motion>", self.on_mouse)
        self.canvas.bind("<Leave>", self.on_leave)

        self.refresh()
        self.tick()

    # Connection -----------------------------------------------------------
    def refresh(self):
        before = self.port.get()
        found = available_ports()
        self.ports = {}
        for device, description, _ in found:
            label = description if device in description else f"{device}  {description}"
            self.ports[label] = device
        names = list(self.ports) + [DEMO]
        self.port["values"] = names
        self.port.set(before if before in names and before != DEMO else names[0])
        arduino = next((label for label, (_, _, kind) in zip(self.ports, found)
                        if kind == "arduino"), None)
        self.tab3d.set_ports(dict(self.ports), arduino)
        if any(kind == "lidar" for _, _, kind in found):
            self.say("Lidar adapter found. Click Connect.")
        elif found:
            self.say("Pick the lidar's port, then click Connect.")
        else:
            self.say("No serial ports found. Plug in the lidar and click Refresh. "
                     "If it still isn't listed, install the CP210x driver.")

    def toggle(self):
        if self.source:
            self.disconnect()
            self.say("Disconnected.")
            return
        name = self.port.get()
        self.source = DemoLidar() if name == DEMO else Lidar(self.ports[name])
        self.points, self.drawn_turn = [], -1
        self.save_btn["state"] = "disabled"
        self.redraw()
        self.say("Connecting...")
        self.connect_btn["text"] = "Disconnect"
        self.port["state"] = self.refresh_btn["state"] = "disabled"
        self.source.start()

    def disconnect(self):
        self.tab3d.cancel()
        if self.source:
            self.source.close()
            self.source = None
        self.connect_btn["text"] = "Connect"
        self.port["state"] = "readonly"
        self.refresh_btn["state"] = "normal"

    def quit(self):
        self.disconnect()
        self.root.destroy()

    def tick(self):
        self.tab3d.tick()
        src = self.source
        if src and src.status == "error":
            message = src.message
            self.disconnect()
            self.say(message, error=True)
        elif src and src.turns and src.turns != self.drawn_turn:
            self.drawn_turn = src.turns
            self.points = src.latest
            self.save_btn["state"] = "normal"
            if self.tabs.index("current") == 0:
                self.draw_points()
            else:
                self.say(f"Lidar connected.   {src.info}")
        self.root.after(50, self.tick)

    # Drawing --------------------------------------------------------------
    def view(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        radius = max(10, min(w, h) / 2 - 34)
        return w / 2, h / 2, radius, float(self.range.get().split()[0])

    def redraw(self):
        c = self.canvas
        c.delete("all")
        self.dots = []
        cx, cy, radius, reach = self.view()
        for deg in range(0, 360, 45):
            x, y = math.sin(math.radians(deg)), -math.cos(math.radians(deg))
            c.create_line(cx, cy, cx + x * radius, cy + y * radius, fill=GRID)
            c.create_text(cx + x * (radius + 18), cy + y * (radius + 18),
                          text=f"{deg}°", fill=MUTED)
        for i in range(1, 5):
            r = radius * i / 4
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline=GRID)
            c.create_text(cx + 4, cy - r + 9, text=f"{reach * i / 4:g} m",
                          fill=MUTED, anchor="w")
        c.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill=TEXT, outline="")
        self.near = c.create_oval(0, 0, 0, 0, outline=NEAR, width=2, state="hidden")
        self.hover = c.create_text(12, 12, anchor="nw", fill=TEXT, text="")
        self.draw_points()

    def draw_points(self):
        c = self.canvas
        cx, cy, radius, reach = self.view()
        scale = radius / (reach * 1000)
        shown = [(a, d) for a, d in self.points if d <= reach * 1000]
        while len(self.dots) < len(shown):
            self.dots.append(c.create_rectangle(0, 0, 0, 0, fill=DOT, outline=""))
        for dot, (a, d) in zip(self.dots, shown):
            x = cx + math.sin(math.radians(a)) * d * scale
            y = cy - math.cos(math.radians(a)) * d * scale
            c.coords(dot, x - 1.5, y - 1.5, x + 1.5, y + 1.5)
            c.itemconfigure(dot, state="normal")
        for dot in self.dots[len(shown):]:
            c.itemconfigure(dot, state="hidden")

        if not self.points:
            c.itemconfigure(self.near, state="hidden")
            return
        a, d = min(self.points, key=lambda p: p[1])
        x = cx + math.sin(math.radians(a)) * d * scale
        y = cy - math.cos(math.radians(a)) * d * scale
        c.coords(self.near, x - 7, y - 7, x + 7, y + 7)
        c.itemconfigure(self.near, state="normal" if d <= reach * 1000 else "hidden")
        c.tag_raise(self.near)
        if self.source:
            info = f"   {self.source.info}" if self.source.info else ""
            self.say(f"Nearest: {d / 1000:.2f} m at {a:.0f}°   "
                     f"{len(self.points)} points{info}")
        self.show_hover()

    def on_mouse(self, event):
        self.mouse = (event.x, event.y)
        self.show_hover()

    def on_leave(self, _):
        self.mouse = None
        self.show_hover()

    def show_hover(self):
        """Show the measurement in the direction the mouse is pointing."""
        text = ""
        if self.mouse and self.points:
            cx, cy, _, _ = self.view()
            deg = math.degrees(math.atan2(self.mouse[0] - cx, cy - self.mouse[1])) % 360
            gap = lambda p: abs((p[0] - deg + 180) % 360 - 180)
            a, d = min(self.points, key=gap)
            text = (f"{a:.1f}°  {d / 1000:.2f} m" if gap((a, d)) < 3
                    else f"{deg:.1f}°  no reading")
        self.canvas.itemconfigure(self.hover, text=text)
        self.canvas.tag_raise(self.hover)

    # Other ----------------------------------------------------------------
    def say(self, text, error=False):
        self.status.configure(text=text, fg=NEAR if error else TEXT)

    def save(self):
        points = list(self.points)  # the scan on screen when Save was clicked
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="scan.csv",
            filetypes=[("CSV file", "*.csv")])
        if not path:
            return
        try:
            with open(path, "w", newline="") as f:
                out = csv.writer(f)
                out.writerow(["angle_deg", "distance_mm"])
                out.writerows((f"{a:.2f}", f"{d:.1f}") for a, d in points)
        except OSError as e:
            messagebox.showerror("C1 Viewer", f"Couldn't save the file.\n\n{e}")


def main():
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    app = App(root)
    if "--selftest" in sys.argv:
        # Used by the GitHub build: run both demos, then report by exit code.
        result = []

        def finish():
            result.append(len(app.points) > 100 and len(app.tab3d.points) > 10000
                          and app.tab3d.scan.state == "done")
            app.quit()

        def scan3d():
            app.tabs.select(1)
            app.tab3d.begin(app.source, None, 5, SPIN)
            root.after(1000, app.tab3d.capture)
            poll()

        def poll():
            root.after(200, poll if app.tab3d.busy else finish)

        app.port.set(DEMO)
        app.toggle()
        root.after(1500, scan3d)
        root.mainloop()
        sys.exit(0 if result == [True] else 1)
    root.mainloop()


if __name__ == "__main__":
    main()
