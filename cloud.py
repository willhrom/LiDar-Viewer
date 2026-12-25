"""Turns lidar slices into a 3D point cloud, and into files."""
import io

import numpy as np


def build_cloud(slices, roll=0.0, offset_mm=0.0, min_mm=150.0, reverse=False,
                side_mm=0.0):
    """Return an (n, 3) array in metres, with z up and the lidar at the origin.

    slices: [(turntable_deg, [(angle_deg, distance_mm), ...]), ...]
            turntable_deg is one number, or an array with one per point.
    The lidar lies on its side, so each slice is a vertical plane.
    roll: how far to rotate each slice so the floor comes out level and down.
    offset_mm: how far the scan plane sits from the turntable's axis,
               towards the lidar's top.
    reverse: mirror the result, for a stand that turned clockwise.
    side_mm: how far the lidar's center sits sideways from that axis.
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
        ang, d = np.radians(a[:, 0] + roll), a[:, 1] / 1000
        across, up = d * np.sin(ang) + side_mm / 1000, d * np.cos(ang)
        off = offset_mm / 1000
        parts.append(np.column_stack((
            off * np.cos(t) - across * np.sin(t),
            off * np.sin(t) + across * np.cos(t),
            up)))
    cloud = np.concatenate(parts) if parts else np.empty((0, 3))
    return cloud * [-1, 1, 1] if reverse else cloud


def height_colors(z):
    """Blue (low) to teal to amber (high), as uint8 RGB."""
    if not len(z):
        return np.empty((0, 3), np.uint8)
    low, high = np.percentile(z, (2, 98))
    f = np.clip((z - low) / max(high - low, 0.01), 0, 1)
    stops = np.array([[70, 110, 220], [79, 209, 197], [255, 180, 84]], float)
    return np.column_stack([np.interp(f, (0, .5, 1), stops[:, i])
                            for i in range(3)]).astype(np.uint8)


def recording_bytes(turns, kind="spin"):
    """A spin scan or a walk exactly as the lidar sent it, as a .npz file."""
    out = io.BytesIO()
    np.savez_compressed(
        out, kind=kind, start=[t[0] for t in turns], end=[t[1] for t in turns],
        count=[len(t[2]) for t in turns],
        points=np.concatenate([np.asarray(t[2], np.float32).reshape(-1, 2) for t in turns]))
    return out.getvalue()


def load_recording(data):
    """Read the bytes of a file made by recording_bytes. Returns (turns, kind)."""
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        ends = np.cumsum(f["count"])
        points, start, end = f["points"], f["start"], f["end"]
        kind = str(f["kind"]) if "kind" in f.files else "spin"
    if points.ndim != 2 or points.shape[1] != 2 or not len(ends) or ends[-1] != len(points):
        raise ValueError("not a C1 Viewer recording")
    return [(float(a), float(b), [tuple(p) for p in points[i:j].tolist()])
            for a, b, i, j in zip(start, end, np.concatenate(([0], ends[:-1])), ends)], kind


def ply_bytes(cloud, colors):
    """The cloud as a .ply file."""
    data = np.empty(len(cloud), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = cloud, colors
    header = ("ply\nformat binary_little_endian 1.0\ncomment units: metres\n"
              f"element vertex {len(cloud)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    return header.encode("ascii") + data.tobytes()
