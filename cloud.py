"""Turns lidar slices into a 3D point cloud, draws it and saves it."""
import numpy as np


def build_cloud(slices, roll=0.0, offset_mm=0.0, min_mm=150.0, reverse=False):
    """Return an (n, 3) array in metres, with z up and the lidar at the origin.

    slices: [(turntable_deg, [(angle_deg, distance_mm), ...]), ...]
            turntable_deg is one number, or an array with one per point.
    The lidar lies on its side, so each slice is a vertical plane.
    roll: how far to rotate each slice so the floor comes out level and down.
    offset_mm: how far the scan plane sits from the turntable's axis,
               towards the lidar's top.
    """
    parts = []
    for table_deg, points in slices:
        if not points:
            continue
        a = np.asarray(points, dtype=np.float64)
        keep = a[:, 1] >= min_mm
        a = a[keep]
        t = np.radians(np.asarray(table_deg, dtype=np.float64))
        t = t[keep] if t.ndim else t
        t = -t if reverse else t
        ang, d = np.radians(a[:, 0] + roll), a[:, 1] / 1000
        across, up = d * np.sin(ang), d * np.cos(ang)
        off = offset_mm / 1000
        parts.append(np.column_stack((
            off * np.cos(t) - across * np.sin(t),
            off * np.sin(t) + across * np.cos(t),
            up)))
    return np.concatenate(parts) if parts else np.empty((0, 3))


def height_colors(z):
    """Blue (low) to teal to amber (high), as uint8 RGB."""
    if not len(z):
        return np.empty((0, 3), np.uint8)
    low, high = np.percentile(z, (2, 98))
    f = np.clip((z - low) / max(high - low, 0.01), 0, 1)
    stops = np.array([[70, 110, 220], [79, 209, 197], [255, 180, 84]], float)
    return np.column_stack([np.interp(f, (0, .5, 1), stops[:, i])
                            for i in range(3)]).astype(np.uint8)


def render(cloud, colors, width, height, yaw, pitch, zoom, background):
    """Draw the cloud and return it as PPM bytes, which Tk can load."""
    img = np.empty((height, width, 3), np.uint8)
    img[:] = background
    if len(cloud):
        low, high = np.percentile(cloud, (1, 99), axis=0)
        p = cloud - (low + high) / 2
        size = max(np.linalg.norm(high - low), 0.1)
        cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        x = p[:, 0] * cy - p[:, 1] * sy
        away = p[:, 0] * sy + p[:, 1] * cy
        y = p[:, 2] * cp + away * sp
        depth = away * cp - p[:, 2] * sp + size * 1.5
        ok = depth > size * 0.05
        x, y, depth, rgb = x[ok], y[ok], depth[ok], colors[ok]
        scale = min(width, height) * 1.35 * zoom / depth
        order = np.argsort(-depth)  # far first, so near points end up on top
        px = (width / 2 + x * scale)[order].astype(int)
        py = (height / 2 - y * scale)[order].astype(int)
        shade = np.clip(1.6 - depth / size * 0.55, 0.35, 1)[order, None]
        rgb = (rgb[order] * shade).astype(np.uint8)
        ok = (px >= 0) & (py >= 0) & (px < width - 1) & (py < height - 1)
        px, py, rgb = px[ok], py[ok], rgb[ok]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            img[py + dy, px + dx] = rgb
    return b"P6 %d %d 255\n" % (width, height) + img.tobytes()


def save_ply(path, cloud, colors):
    data = np.empty(len(cloud), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = cloud, colors
    header = ("ply\nformat binary_little_endian 1.0\ncomment units: metres\n"
              f"element vertex {len(cloud)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
