"""Makes the room report: a PDF with the plan, sizes and material estimates."""
import math
import string
import struct
import time

import numpy as np

from plan import area_text, length_text

INK, SOFT, LINE = (0.114, 0.2, 0.271), (0.33, 0.42, 0.48), (0.76, 0.82, 0.82)
MARK, FLOOR, THING, WHITE = (0.64, 0.1, 0.36), (0.875, 0.914, 0.918), (0.66, 0.75, 0.78), (1, 1, 1)
WIDE, TALL, EDGE = 612, 792, 48      # US Letter, in points
SQFT = 10.7639
# Letter widths of Helvetica and Helvetica Bold, in thousandths, from space to ~.
_PLAIN = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + \
    [556] * 10 + [278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722,
                  278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
                  667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556,
                  222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500,
                  500, 500, 334, 260, 334, 584]


class Page:
    def __init__(self):
        self.out, self.images = [], []

    def put(self, text):
        self.out.append(text)

    def fill(self, color):
        self.put("%.3f %.3f %.3f rg" % color)

    def pen(self, color, width):
        self.put("%.3f %.3f %.3f RG %.2f w" % (*color, width))

    def shape(self, points, how="f"):
        self.put(" ".join(f"{x:.2f} {y:.2f} {'l' if k else 'm'}"
                          for k, (x, y) in enumerate(points)) + " " + how)

    def text(self, x, y, words, size=10, color=INK, bold=False, align=0.0, turn=0.0):
        """align: 0 starts at x, 0.5 is centered on it, 1 ends there."""
        words = str(words)
        x0 = -text_width(words, size, bold) * align
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        safe = words.encode("cp1252", "replace").decode("cp1252")
        safe = safe.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        self.fill(color)
        self.put(f"BT /{'B' if bold else 'R'} {size} Tf {c:.4f} {s:.4f} {-s:.4f} {c:.4f} "
                 f"{x + x0 * c:.2f} {y + x0 * s:.2f} Tm ({safe}) Tj ET")


def text_width(words, size, bold=False):
    total = sum(_PLAIN[ord(c) - 32] if 32 <= ord(c) < 127 else 556 for c in words)
    return total * size / 1000 * (1.06 if bold else 1)


def write_pdf(pages, title):
    """Put the pages into a PDF file. The two fonts are built into every PDF reader."""
    things = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
              b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
              b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
              b"/Encoding /WinAnsiEncoding >>"]
    kids = []
    for page in pages:
        pictures = ""
        for k, (data, w, h) in enumerate(page.images):
            things.append(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace "
                          b"/DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\n"
                          b"stream\n" % (w, h, len(data)) + data + b"\nendstream")
            pictures += f"/P{k} {len(things)} 0 R "
        body = "\n".join(page.out).encode("cp1252", "replace")
        things.append(b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream")
        things.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDE} {TALL}] /Contents "
                       f"{len(things)} 0 R /Resources << /Font << /R 3 0 R /B 4 0 R >> "
                       f"/XObject << {pictures}>> >> >>").encode())
        kids.append(len(things))
    things[1] = (f"<< /Type /Pages /Count {len(kids)} /Kids "
                 f"[{' '.join(f'{k} 0 R' for k in kids)}] >>").encode()
    things.append(b"<< /Title <FEFF" + title.encode("utf-16-be").hex().encode()
                  + b"> /Producer (C1 Viewer) >>")
    out, places = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for k, thing in enumerate(things):
        places.append(len(out))
        out += b"%d 0 obj\n" % (k + 1) + thing + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(things) + 1)
    out += b"".join(b"%010d 00000 n \n" % p for p in places)
    out += (b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(things) + 1, len(things), start))
    return bytes(out)


def jpeg_size(data):
    """(width, height) of a plain color JPEG, or None if it isn't one."""
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 < len(data) and data[at] == 0xFF:
        kind, size = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
        if kind in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[at + 5:at + 9])
            return (w, h) if data[at + 9] == 3 and w and h else None
        at += 2 + size
    return None


def _inside(points, edge):
    x, y = points.T
    hit = np.zeros(len(points), bool)
    for (x1, y1), (x2, y2) in zip(edge, edge[1:] + edge[:1]):
        rows = (y1 > y) != (y2 > y)
        if rows.any():
            hit[rows] ^= x[rows] < x1 + (y[rows] - y1) * (x2 - x1) / (y2 - y1)
    return hit


def names(count):
    """A to Z, then AA, AB and so on."""
    letters = string.ascii_uppercase
    return [letters[k] if k < 26 else letters[k // 26 - 1] + letters[k % 26]
            for k in range(count)]


def quantities(room):
    """Measure every wall, and how much of it faces a floor that the lidar saw."""
    height = room["ceiling"] - room["floor"]
    rows = []
    for index, (x1, y1, x2, y2) in enumerate(room["walls"]):
        a, way = np.array([x1, y1]), np.array([x2 - x1, y2 - y1])
        length = float(np.hypot(*way))
        across = np.array([-way[1], way[0]]) / length
        spots = a + way * np.linspace(0.05, 0.95, 19)[:, None]
        sides = 0
        for side in (0.25, -0.25):
            seen = np.zeros(len(spots), bool)
            for _, edge in room["outlines"]:
                seen |= _inside(spots + across * side, edge)
            sides += seen.mean() > 0.3
        glass = sum(math.hypot(o["line"][2] - o["line"][0], o["line"][3] - o["line"][1])
                    * (o["high"] - o["low"]) for o in room["openings"] if o["wall"] == index)
        rows.append({"length": length, "sides": max(1, int(sides)),
                     "area": max(0.0, length * height - glass)})
    return {"height": height, "walls": rows, "floor": room["area"],
            "paint": sum(r["area"] * r["sides"] for r in rows),
            "trim": sum(r["length"] * r["sides"] for r in rows)}


def estimates(q, units, coats, spread, waste, paint_price, floor_price):
    """Rows of (what, amount, how it was worked out, cost or None)."""
    metric = units == "m"
    wall, floor = (q["paint"], q["floor"]) if metric else (q["paint"] * SQFT, q["floor"] * SQFT)
    paint = wall * coats / spread
    buy = math.ceil(paint - 1e-6)
    boards = floor * (1 + waste / 100)
    unit, square = ("liter", "m²") if metric else ("gallon", "sq ft")
    rows = [
        (f"Wall paint, {coats} {'coat' if coats == 1 else 'coats'}",
         f"{buy} {unit}{'' if buy == 1 else 's'}",
         f"{paint:.1f} needed at {spread:g} {square} per {unit}",
         buy * paint_price if paint_price else None),
        ("Flooring", f"{boards:.0f} {square}", f"{floor:.0f} {square} of floor plus {waste:g}% waste",
         boards * floor_price if floor_price else None),
        ("Baseboard", length_text(q["trim"], units), "along every wall face, before cuts", None)]
    return rows


def _plan(page, room, items, units, box):
    """Draw the floor plan inside box = (left, bottom, width, height)."""
    points = [p for w in room["walls"] for p in ((w[0], w[1]), (w[2], w[3]))]
    points += [p for _, edge in room["outlines"] for p in edge]
    x0, x1 = min(p[0] for p in points) - 0.4, max(p[0] for p in points) + 0.4
    y0, y1 = min(p[1] for p in points) - 0.4, max(p[1] for p in points) + 0.4
    left, bottom, wide, tall = box
    k = min(wide / (x1 - x0), tall / (y1 - y0))
    left += (wide - k * (x1 - x0)) / 2
    bottom += (tall - k * (y1 - y0)) / 2

    def at(x, y):
        return left + (x - x0) * k, bottom + (y - y0) * k

    page.fill(FLOOR)
    for _, edge in room["outlines"]:
        page.shape([at(*p) for p in edge])
    page.fill(THING)
    for x, y, _ in room["things"]:
        page.shape([at(x + u, y + v) for u, v in ((-.052, -.052), (.052, -.052), (.052, .052),
                                                  (-.052, .052))])
    page.put("2 J")
    page.pen(INK, max(1.6, 0.1 * k))
    for a, b, c, d in room["walls"]:
        page.shape([at(a, b), at(c, d)], "S")
    page.put("0 J")
    for o in room["openings"]:
        a, b, c, d = o["line"]
        if o["kind"] == "window":
            page.pen(WHITE, max(0.8, 0.06 * k))
            page.shape([at(a, b), at(c, d)], "S")
        elif o["kind"] == "door":
            size, start = math.hypot(c - a, d - b), math.atan2(d - b, c - a)
            page.pen(INK, 0.6)
            page.shape([at(a, b)] + [at(a + size * math.cos(start + t * math.pi / 24),
                                        b + size * math.sin(start + t * math.pi / 24))
                                     for t in range(12, -1, -1)], "S")
    for x, y, w, d, turn, name in items:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        page.fill(WHITE)
        page.pen(INK, 0.8)
        page.shape([at(x + u * w / 2 * c - v * d / 2 * s, y + u * w / 2 * s + v * d / 2 * c)
                    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], "b")
        px, py = at(x, y)
        page.text(px, py - 2.5, name, 7, INK, align=0.5)
    for name, (a, b, c, d) in zip(names(len(room["walls"])), room["walls"]):
        px, py = at((a + c) / 2, (b + d) / 2)
        r = 6 if len(name) == 1 else 8
        page.fill(WHITE)
        page.pen(MARK, 0.8)
        page.shape([(px + r * math.cos(t * math.pi / 8), py + r * math.sin(t * math.pi / 8))
                    for t in range(16)], "b")
        page.text(px, py - 2.7, name, 7.5, MARK, True, 0.5)
    unit, words = (1.0, "1 m") if units == "m" else (0.9144, "3 ft")
    page.pen(INK, 1)
    page.shape([(box[0], box[1] + 4), (box[0], box[1]), (box[0] + unit * k, box[1]),
                (box[0] + unit * k, box[1] + 4)], "S")
    page.text(box[0] + unit * k + 5, box[1] - 1, words, 8, SOFT)


def make(room, items, marks, units, options, picture=None):
    """Return the report as PDF bytes."""
    title = options["title"]
    q = quantities(room)
    pages = [Page()]
    page = pages[0]
    page.text(EDGE, TALL - 66, title, 24, bold=True)
    now = time.localtime()
    page.text(EDGE, TALL - 84, f"Room report, {time.strftime('%B', now)} {now.tm_mday}, "
              f"{now.tm_year}", 10.5, SOFT)
    doors = sum(o["kind"] == "door" for o in room["openings"])
    windows = sum(o["kind"] == "window" for o in room["openings"])
    facts = [("Floor seen", area_text(q["floor"], units)),
             ("Ceiling, assumed" if room["flat"] else "Ceiling, estimated",
              length_text(q["height"], units)),
             ("Walls", str(len(q["walls"]))), ("Doorways", str(doors))]
    if not room["flat"]:
        facts.append(("Windows", str(windows)))
    for k, (name, value) in enumerate(facts):
        x = EDGE + k * (WIDE - 2 * EDGE) / len(facts)
        page.text(x, TALL - 122, value, 17, bold=True)
        page.text(x, TALL - 136, name, 9, SOFT)
    page.pen(LINE, 0.8)
    page.shape([(EDGE, TALL - 150), (WIDE - EDGE, TALL - 150)], "S")
    _plan(page, room, items, units, (EDGE, 84, WIDE - 2 * EDGE, TALL - 250))
    page.text(EDGE, 58, "Letters match the wall table. Sizes come from a lidar scan and can be "
              "several centimeters off." if units == "m" else
              "Letters match the wall table. Sizes come from a lidar scan and can be a few "
              "inches off.", 8.5, SOFT)

    page = Page()
    pages.append(page)
    y = TALL - 60
    size = jpeg_size(picture) if picture else None
    if size:
        scale = min((WIDE - 2 * EDGE) / size[0], 260 / size[1])
        w, h = size[0] * scale, size[1] * scale
        page.images.append((picture, *size))
        page.put(f"q {w:.2f} 0 0 {h:.2f} {(WIDE - w) / 2:.2f} {y - h + 14:.2f} cm /P0 Do Q")
        y -= h + 14

    def table(heading, columns, rows, foot=""):
        """columns: [(name, x, align), ...]. Moves to a new page when this one is full."""
        nonlocal page, y

        def top():
            nonlocal y
            page.text(EDGE, y, heading, 14, bold=True)
            y -= 20
            for name, x, align in columns:
                page.text(x, y, name, 8.5, SOFT, align=align)
            y -= 5
            page.pen(INK, 0.8)
            page.shape([(EDGE, y), (WIDE - EDGE, y)], "S")
            y -= 13

        if y < 60 + 20 + 18 + 16 * min(len(rows), 4) + 20:
            page, y = Page(), TALL - 60
            pages.append(page)
        top()
        for row in rows:
            if y < 62:
                page, y = Page(), TALL - 60
                pages.append(page)
                top()
            for (_, x, align), cell in zip(columns, row):
                page.text(x, y, cell, 9.5, align=align)
            page.pen(LINE, 0.4)
            page.shape([(EDGE, y - 5), (WIDE - EDGE, y - 5)], "S")
            y -= 16
        if foot:
            for line in foot if isinstance(foot, list) else [foot]:
                page.text(EDGE, y, line, 8.5, SOFT)
                y -= 11
        y -= 20

    right = WIDE - EDGE
    rows = estimates(q, units, options["coats"], options["spread"], options["waste"],
                     options["paintPrice"], options["floorPrice"])
    priced = any(r[3] is not None for r in rows)
    cells = [(a, b, c) + ((f"${d:,.0f}" if d is not None else "",) if priced else ())
             for a, b, c, d in rows]
    if priced:
        cells.append(("Total", "", "materials you priced, before tax",
                      f"${sum(r[3] or 0 for r in rows):,.0f}"))
    table("Materials", [("Item", EDGE, 0), ("Amount", 190, 0), ("Based on", 280, 0)]
          + ([("Cost", right, 1)] if priced else []), cells,
          ["These cover only the walls and floor the lidar saw. Hidden walls and floor under "
           "furniture may be missing,", "and paint isn't reduced for doors. Measure by hand "
           "before you buy."])
    table("Walls", [("Wall", EDGE, 0), ("Length", 190, 1), ("Height", 280, 1),
                    ("Area, one side", 390, 1), ("Sides facing a room", right, 1)],
          [(name, length_text(r["length"], units), length_text(q["height"], units),
            area_text(r["area"], units), str(r["sides"]))
           for name, r in zip(names(len(q["walls"])), q["walls"])],
          "Heights are assumed, because a walk measures at one height only."
          if room["flat"] else "")
    if room["openings"]:
        words = {"door": "Doorway", "opening": "Wide opening", "window": "Window"}
        table("Doorways and windows" if windows else "Doorways",
              [("Type", EDGE, 0), ("Width", 240, 1)] + ([("Height", 340, 1)] if windows else []),
              [(words[o["kind"]], length_text(math.hypot(
                  o["line"][2] - o["line"][0], o["line"][3] - o["line"][1]), units),
                length_text(o["high"] - o["low"], units) if o["kind"] == "window" else "")
               for o in room["openings"]], "Found automatically, so check them by eye.")
    if items:
        table("Planned furniture", [("Item", EDGE, 0), ("Width", 290, 1), ("Depth", 390, 1)],
              [(name, length_text(w, units), length_text(d, units))
               for _, _, w, d, _, name in items])
    if marks:
        table("Your measurements", [("Type", EDGE, 0), ("Size", 240, 1)],
              [(m["kind"].capitalize(), mark_text(m, units)) for m in marks])
    for k, p in enumerate(pages):
        p.text(EDGE, 30, "Made with C1 Viewer. Estimates only, not for construction.", 8, SOFT)
        p.text(right, 30, f"Page {k + 1} of {len(pages)}", 8, SOFT, align=1)
    return write_pdf(pages, title)


def mark_text(mark, units):
    p = np.array(mark["points"], float)
    if mark["kind"] == "area":
        x, y = p[:, 0], p[:, 1]
        return area_text(abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2, units)
    if mark["kind"] == "angle":
        a, b = p[0] - p[1], p[2] - p[1]
        cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
        return f"{math.degrees(math.acos(np.clip(cos, -1, 1))):.1f}°"
    return length_text(float(np.linalg.norm(p[0] - p[1])), units)
