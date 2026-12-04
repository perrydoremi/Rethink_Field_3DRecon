"""Small geometry helpers shared by the pipeline stages (numpy only)."""

from __future__ import annotations

import numpy as np


def qvec_to_rotmat(q) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def unit(v) -> np.ndarray:
    """``v`` scaled to length 1."""
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)


def rotation_angle_deg(R) -> float:
    """Angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def fit_plane_ransac(points: np.ndarray, threshold: float, iterations: int = 400,
                     normal_hint=None, max_tilt_deg: float = 35.0, rng=None):
    """RANSAC plane fit. Returns ``(normal, d, inlier_mask)`` with ``normal . x + d = 0``.

    ``normal_hint`` (unit vector) rejects candidate planes tilted more than
    ``max_tilt_deg`` from it and orients the returned normal towards it.
    """
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    best = (None, None, np.zeros(n, bool))
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iterations):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx]
        nrm = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(nrm)
        if norm < 1e-12:
            continue
        nrm /= norm
        if normal_hint is not None:
            c = float(np.dot(nrm, normal_hint))
            if abs(c) < cos_max:
                continue
            if c < 0:
                nrm = -nrm
        d = -float(np.dot(nrm, p0))
        dist = np.abs(pts @ nrm + d)
        inl = dist < threshold
        if inl.sum() > best[2].sum():
            best = (nrm, d, inl)
    nrm, d, inl = best
    if nrm is None:
        raise RuntimeError("plane fit failed")
    # refine with the inliers (least squares)
    c = pts[inl].mean(axis=0)
    u, s, vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
    nrm_ref = vt[2]
    if np.dot(nrm_ref, nrm) < 0:
        nrm_ref = -nrm_ref
    d_ref = -float(np.dot(nrm_ref, c))
    inl = np.abs(pts @ nrm_ref + d_ref) < threshold
    return nrm_ref, d_ref, inl


def voxel_downsample(points: np.ndarray, voxel: float, colors=None, weights=None, min_count: int = 1):
    """Average points per voxel. Returns (points, colors or None, counts)."""
    pts = np.asarray(points, dtype=np.float64)
    keys = np.floor(pts / voxel).astype(np.int64)
    # pack to a single int key
    kmin = keys.min(axis=0)
    keys -= kmin
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    uniq, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.zeros((len(uniq), 3))
    np.add.at(out, inv, pts)
    out /= counts[:, None]
    col = None
    if colors is not None:
        col = np.zeros((len(uniq), 3))
        np.add.at(col, inv, np.asarray(colors, dtype=np.float64))
        col /= counts[:, None]
    keep = counts >= min_count
    return out[keep], (col[keep] if col is not None else None), counts[keep]


def write_ply(path, points, colors=None):
    """Binary little-endian PLY with optional uchar RGB."""
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    has_c = colors is not None
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if has_c:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header += ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        if has_c:
            col = np.asarray(colors)
            if col.dtype != np.uint8:
                col = np.clip(col * (255.0 if col.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
            f.write(rec.tobytes())
        else:
            f.write(np.ascontiguousarray(pts).tobytes())


def read_ply_xyzrgb(path):
    """Read a binary PLY written by ``write_ply`` (float xyz + optional uchar rgb)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line == "end_header":
                break
        n = int([h for h in header if h.startswith("element vertex")][0].split()[-1])
        has_c = any("red" in h for h in header)
        if has_c:
            rec = np.frombuffer(f.read(n * 15), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            pts = np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)
            col = np.stack([rec["r"], rec["g"], rec["b"]], 1)
            return pts, col
        pts = np.frombuffer(f.read(n * 12), dtype="<f4").reshape(n, 3).astype(np.float64)
        return pts, None
