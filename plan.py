"""Draws a floor plan with dimensions, as SVG."""
import math
from html import escape

INK, TINT, THINGS, MARK = "#1d3345", "#dfe9ea", "#a9bfc6", "#a3195b"


def length_text(metres, units):
    if units == "m":
        return f"{metres:.2f} m"
    inches = round(metres / 0.0254)
    return f"{inches // 12}' {inches % 12}\""


def area_text(square_metres, units):
    if units == "m":
        return f"{square_metres:.1f} m²"
    return f"{square_metres * 10.7639:.0f} sq ft"


def draw(room, units, items=()):
    """Return the plan as SVG text, at 80 pixels per metre.

    items: planned furniture, [(x, y, width, depth, turn in degrees, name), ...].
    """
    k = 80
    points = [p for w in room["walls"] for p in ((w[0], w[1]), (w[2], w[3]))]
    points += [p for _, edge in room["outlines"] for p in edge]
    x0, x1 = min(p[0] for p in points) - 0.9, max(p[0] for p in points) + 0.9
    y0, y1 = min(p[1] for p in points) - 1.5, max(p[1] for p in points) + 0.9

    def at(x, y):
        return f"{(x - x0) * k:.1f},{(y1 - y) * k:.1f}"

    w, h = (x1 - x0) * k, (y1 - y0) * k
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
           f'viewBox="0 0 {w:.0f} {h:.0f}" font-family="Barlow, Arial, sans-serif">',
           '<rect width="100%" height="100%" fill="#fbfcfb"/>']
    for _, edge in room["outlines"]:
        out.append(f'<polygon points="{" ".join(at(*p) for p in edge)}" fill="{TINT}"/>')
    for x, y, _ in room["things"]:
        left, top = at(x - 0.05, y + 0.05).split(",")
        out.append(f'<rect x="{left}" y="{top}" width="{k * .1 + .4:.1f}" '
                   f'height="{k * .1 + .4:.1f}" fill="{THINGS}"/>')
    for a, b, c, d in room["walls"]:
        out.append(f'<path d="M{at(a, b)} L{at(c, d)}" stroke="{INK}" stroke-width="8" '
                   'stroke-linecap="square"/>')
    for o in room["openings"]:
        a, b, c, d = o["line"]
        if o["kind"] == "window":
            out.append(f'<path d="M{at(a, b)} L{at(c, d)}" stroke="#fbfcfb" stroke-width="5"/>'
                       f'<path d="M{at(a, b)} L{at(c, d)}" stroke="{INK}" stroke-width="1.5"/>')
        elif o["kind"] == "door":
            size = math.hypot(c - a, d - b)
            leaf = a - (d - b), b + (c - a)          # the door, standing open
            out.append(f'<path d="M{at(a, b)} L{at(*leaf)} A{size * k:.1f} {size * k:.1f} 0 0 1 '
                       f'{at(c, d)}" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    for x, y, w, d, turn, name in items:
        px, py = at(x, y).split(",")
        out.append(f'<g transform="translate({px} {py}) rotate({-turn:.1f})"><rect '
                   f'x="{-w * k / 2:.1f}" y="{-d * k / 2:.1f}" width="{w * k:.1f}" '
                   f'height="{d * k:.1f}" fill="#fff" fill-opacity=".8" stroke="{INK}" '
                   f'stroke-width="1.5"/><text text-anchor="middle" dominant-baseline="middle" '
                   f'font-size="14" fill="{INK}">{escape(name)}</text></g>')
    for a, b, c, d in room["walls"]:
        size = math.hypot(c - a, d - b)
        if size < 0.6:
            continue
        # Put the label outside: on the side away from the nearest lidar.
        mx, my = (a + c) / 2, (b + d) / 2
        nx, ny = (b - d) / size, (c - a) / size
        ox, oy = min((o for o, _ in room["outlines"]),
                     key=lambda o: math.hypot(o[0] - mx, o[1] - my))
        if (ox - mx) * nx + (oy - my) * ny > 0:
            nx, ny = -nx, -ny
        turn = -math.degrees(math.atan2(d - b, c - a))
        turn = turn - 180 if turn > 90.1 else turn + 180 if turn <= -89.9 else turn
        px, py = at(mx + nx * 0.24, my + ny * 0.24).split(",")
        out.append(f'<text x="{px}" y="{py}" transform="rotate({turn:.1f} {px} {py})" '
                   f'text-anchor="middle" dominant-baseline="middle" font-size="17" '
                   f'fill="{MARK}">{length_text(size, units)}</text>')
    height = "" if room["flat"] else (
        f', ceiling {length_text(room["ceiling"] - room["floor"], units)}')
    unit, name = (1.0, "1 m") if units == "m" else (0.9144, "3 ft")
    bx, by = 0.5 * k, h - 0.45 * k
    out.append(f'<path d="M{bx} {by - 6}v6h{unit * k:.1f}v-6" fill="none" stroke="{INK}" '
               f'stroke-width="2"/><text x="{bx + unit * k + 10:.1f}" y="{by}" font-size="16" '
               f'fill="{INK}">{name}</text>')
    out.append(f'<text x="{w - .5 * k:.1f}" y="{by}" text-anchor="end" font-size="16" '
               f'fill="{INK}">Floor seen {area_text(room["area"], units)}{height}. '
               'Lidar estimate, not for construction.</text></svg>')
    return "\n".join(out)


def dxf(room, units, items=()):
    """The plan as a DXF drawing (R12, which every CAD program opens), in metres."""
    out = []

    def put(*pairs):
        for code, value in pairs:
            out.append(f"{code}\n{value:.4f}" if isinstance(value, float) else f"{code}\n{value}")

    def line(layer, a, b, c, d):
        put((0, "LINE"), (8, layer), (10, float(a)), (20, float(b)), (30, 0.0),
            (11, float(c)), (21, float(d)), (31, 0.0))

    def loop(layer, corners):
        for p, q in zip(corners, corners[1:] + corners[:1]):
            line(layer, *p, *q)

    def text(layer, x, y, words, turn=0.0, height=0.12):
        put((0, "TEXT"), (8, layer), (10, float(x)), (20, float(y)), (30, 0.0), (40, height),
            (1, words), (50, float(turn)))

    layers = (("WALLS", 7), ("DOORS", 3), ("WINDOWS", 5), ("FURNITURE", 8), ("PLANNED", 30),
              ("DIMENSIONS", 6))
    put((0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1009"), (0, "ENDSEC"),
        (0, "SECTION"), (2, "TABLES"), (0, "TABLE"), (2, "LAYER"), (70, len(layers)))
    for name, color in layers:
        put((0, "LAYER"), (2, name), (70, 0), (62, color), (6, "CONTINUOUS"))
    put((0, "ENDTAB"), (0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES"))
    for a, b, c, d in room["walls"]:
        size = math.hypot(c - a, d - b)
        ux, uy = (c - a) / size * 0.05, (d - b) / size * 0.05
        loop("WALLS", [(a - ux + uy, b - uy - ux), (c + ux + uy, d + uy - ux),
                       (c + ux - uy, d + uy + ux), (a - ux - uy, b - uy + ux)])
        turn = math.degrees(math.atan2(d - b, c - a))
        turn = turn - 180 if turn > 90.1 else turn + 180 if turn <= -89.9 else turn
        text("DIMENSIONS", (a + c) / 2, (b + d) / 2, length_text(size, units), turn)
    for o in room["openings"]:
        line("WINDOWS" if o["kind"] == "window" else "DOORS", *o["line"])
    cells = {(round(x / 0.1 - 0.5), round(y / 0.1 - 0.5)) for x, y, _ in room["things"]}
    for i, j in cells:                               # only the outer edges
        for di, dj, ends in ((-1, 0, (0, 0, 0, 1)), (1, 0, (1, 0, 1, 1)),
                             (0, -1, (0, 0, 1, 0)), (0, 1, (0, 1, 1, 1))):
            if (i + di, j + dj) not in cells:
                line("FURNITURE", *((v + (i, j)[n % 2]) * 0.1 for n, v in enumerate(ends)))
    for x, y, w, d, turn, name in items:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        loop("PLANNED", [(x + u * w / 2 * c - v * d / 2 * s, y + u * w / 2 * s + v * d / 2 * c)
                         for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        text("PLANNED", x, y, name.encode("ascii", "replace").decode(), turn)
    put((0, "ENDSEC"), (0, "EOF"))
    return "\n".join(out) + "\n"
