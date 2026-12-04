"""Stage C: fuse the per-frame depth maps into one point cloud of the row.

Every pair's disparity becomes depth in the rectified left camera
(``Z = f B / d``, SfM units). Pixels at the border of the validity mask and at
disparity jumps are dropped; the rest are unprojected, moved into the row frame
and voxel-averaged. A voxel is kept when at least two stereo pairs support it,
which removes most false surfaces around thin branches. The ground plane is
then refined on the dense cloud and the row frame updated so that the ground
is exactly ``z = 0``.

The cloud is still in COLMAP units here; ``parse_row.py`` finds the trellis
posts and sets the metric scale. A provisional scale from the camera height
(``ROUGH_CAMERA_HEIGHT_M``) only sizes the voxels and the depth cut-offs.

Outputs under ``outputs/<row>/fused/``: ``cloud_units.ply`` (row frame, SfM
units, RGB), ``fused.json`` (counts, bounds, provisional scale).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from . import config, sfm
from .geometry import fit_plane_ransac, unit, voxel_downsample, write_ply

log = logging.getLogger("img2sim.fuse")

# Assumed camera height above the ground: the provisional scale that sizes the voxels and the cut-offs.
ROUGH_CAMERA_HEIGHT_M = 1.4
VOXEL_M = 0.015
# Points beyond this distance from the camera are dropped.
MAX_DEPTH_M = 9.0
# Half-width, across the row, of the box kept around the camera path.
MAX_LATERAL_M = 7.0
MAX_HEIGHT_M = 4.5
# Pixels where the disparity changes faster than this lie on a depth jump and are dropped.
MAX_DISP_GRADIENT_PX = 1.5
PIXEL_STRIDE = 1


def pair_points(pair_dir: Path, T_row: np.ndarray, scale_rough: float, stride: int = PIXEL_STRIDE):
    """Points (row frame, SfM units) and colours of one pair's depth map."""
    meta = json.loads((pair_dir / "meta.json").read_text())
    disp = np.load(pair_dir / "disp.npy")
    valid = cv2.imread(str(pair_dir / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    left = cv2.imread(str(pair_dir / "left.png"))[..., ::-1]
    K = np.array(meta["K"])
    B = float(meta["baseline_units"])
    R_wl = np.array(meta["R_wl"])
    C_l = np.array(meta["C_l"])
    H, W = disp.shape
    d = np.where(np.isfinite(disp), disp, 0.0)
    gy, gx = np.gradient(d)
    ok = valid & np.isfinite(disp) & (disp > 0.3) & (np.hypot(gx, gy) < MAX_DISP_GRADIENT_PX)
    Z = K[0, 0] * B / np.where(ok, disp, 1.0)
    ok &= (Z > 0.05) & (Z < MAX_DEPTH_M / scale_rough)
    if stride > 1:
        m = np.zeros_like(ok)
        m[::stride, ::stride] = True
        ok &= m
    vv, uu = np.nonzero(ok)
    z = Z[vv, uu]
    x = (uu - K[0, 2]) / K[0, 0] * z
    y = (vv - K[1, 2]) / K[1, 1] * z
    X_cam = np.stack([x, y, z], 1)
    X_sfm = X_cam @ R_wl + C_l  # R_wl^T X + C
    X_row = X_sfm @ T_row[:3, :3].T + T_row[:3, 3]
    col = left[vv, uu]
    return X_row, col, meta


def fuse(row: str, voxel_m: float = VOXEL_M, min_views: int = 2) -> dict:
    """Fuse ``<row>/stereo`` into ``<row>/fused/cloud_units.ply`` and refine the ground plane of the row frame."""
    rd = config.row_dir(row)
    model, frame = sfm.load_model(row)
    T_row = sfm.row_transform(frame)  # SfM units, also when frame.json already holds a scale
    if frame.get("scale_m_per_unit"):
        T_row = sfm.row_transform(dict(frame, scale_m_per_unit=None))
    scale_rough = ROUGH_CAMERA_HEIGHT_M / frame["camera_height_units"]
    voxel = voxel_m / scale_rough
    manifest = json.loads((rd / "stereo" / "manifest.json").read_text())
    pairs = [Path(m["left"]).parent for m in manifest if Path(m["disp"]).exists()]
    log.info("%s: fusing %d depth maps (rough scale %.3f m/unit, voxel %.4f units)", row, len(pairs), scale_rough, voxel)
    chunks_p, chunks_c = [], []
    n_raw = 0
    for k, pd in enumerate(pairs):
        P, Cc, meta = pair_points(pd, T_row, scale_rough)
        keep = (np.abs(P[:, 1]) < MAX_LATERAL_M / scale_rough) & (P[:, 2] > -0.5 / scale_rough) & (P[:, 2] < MAX_HEIGHT_M / scale_rough)
        P, Cc = P[keep], Cc[keep]
        n_raw += len(P)
        # one vote per pair per voxel: downsample at the final voxel size first
        Pv, Cv, _ = voxel_downsample(P, voxel, colors=Cc)
        chunks_p.append(Pv)
        chunks_c.append(Cv)
        if k % 20 == 0:
            log.info("  pair %d/%d: %d points -> %d voxels", k + 1, len(pairs), len(P), len(Pv))
    P = np.concatenate(chunks_p)
    Cc = np.concatenate(chunks_c)
    Pf, Cf, counts = voxel_downsample(P, voxel, colors=Cc, min_count=min_views)
    log.info("%s: %d raw points -> %d voxels seen by >= %d frames", row, n_raw, len(Pf), min_views)

    # ground refinement on the dense cloud: points near the provisional ground
    near = (np.abs(Pf[:, 2]) < 0.4 / scale_rough) & (np.abs(Pf[:, 1]) < 3.0 / scale_rough)
    normal, d, inl = fit_plane_ransac(Pf[near], threshold=0.03 / scale_rough, iterations=500,
                                      normal_hint=np.array([0, 0, 1.0]), max_tilt_deg=15.0)
    up = unit(normal)
    log.info("%s: ground plane normal %s, %d inliers; tilt %.2f deg", row, np.round(up, 4), inl.sum(),
             np.degrees(np.arccos(min(1.0, up[2]))))
    # rotation taking `up` to +z, about the axis up x z
    axis = np.cross(up, [0, 0, 1.0])
    s = np.linalg.norm(axis)
    if s > 1e-9:
        axis /= s
        ang = np.arctan2(s, up[2])
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rc = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
    else:
        Rc = np.eye(3)
    # plane: up . x + d = 0 -> after rotation z = -d
    Pf = Pf @ Rc.T
    Pf[:, 2] += d
    # fold into the row frame transform: x_row' = Rc x_row + [0,0,d]
    R_old, t_old = np.array(frame["R"]), np.array(frame["t"])
    frame["R"] = (Rc @ R_old).tolist()
    frame["t"] = (Rc @ t_old + np.array([0, 0, d])).tolist()
    # camera height after refinement
    C_row = model["C"] @ np.array(frame["R"]).T + np.array(frame["t"])
    frame["camera_height_units"] = float(np.median(C_row[:, 2]))
    frame["ground_refined"] = True
    (rd / "sfm" / "frame.json").write_text(json.dumps(frame, indent=2))

    out = rd / "fused"
    out.mkdir(exist_ok=True)
    write_ply(out / "cloud_units.ply", Pf, Cf)
    info = {"row": row, "pairs": len(pairs), "raw_points": int(n_raw), "voxels": int(len(Pf)),
            "voxel_units": voxel, "scale_rough_m_per_unit": scale_rough,
            "bounds_units": {"min": Pf.min(axis=0).tolist(), "max": Pf.max(axis=0).tolist()},
            "camera_height_units": frame["camera_height_units"]}
    (out / "fused.json").write_text(json.dumps(info, indent=2))
    log.info("%s: wrote %s", row, out / "cloud_units.ply")
    return info


def side_views(row: str, cloud_path: Path | None = None, scale: float | None = None) -> Path:
    """Top and side scatter plots of the fused cloud for a quick look."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .geometry import read_ply_xyzrgb

    rd = config.row_dir(row)
    cloud_path = cloud_path or rd / "fused" / "cloud_units.ply"
    P, Cc = read_ply_xyzrgb(cloud_path)
    s = scale or 1.0
    P = P * s
    sel = np.random.default_rng(0).choice(len(P), min(len(P), 600000), replace=False)
    P, Cc = P[sel], Cc[sel]
    fig, ax = plt.subplots(2, 1, figsize=(24, 12))
    ax[0].scatter(P[:, 0], P[:, 1], s=0.05, c=Cc / 255.0)
    ax[0].set_aspect("equal"); ax[0].set_title(f"{row}: top view ({'m' if scale else 'units'})")
    near = np.abs(P[:, 1] - np.median(P[(P[:, 2] > 0.3 * s) & (P[:, 2] < 1.0 * s), 1])) < 0.8 * s
    ax[1].scatter(P[near, 0], P[near, 2], s=0.05, c=Cc[near] / 255.0)
    ax[1].set_aspect("equal"); ax[1].set_title("side view of the near row band")
    out = cloud_path.with_suffix(".png")
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)
    return out
