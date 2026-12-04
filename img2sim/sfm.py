"""Stage A: camera poses and intrinsics of a row's frame sequence.

Each row is a monocular video from a camera that moves along the row, so the
poses come from COLMAP sequential structure-from-motion (no loop detection) on
every ``FRAME_STEP``-th frame at the working resolution. Only the first pass
along the row is kept. The sparse model is then expressed in a *row frame*:

- origin: the first camera projected onto the ground plane,
- ``+y``: the mean viewing direction projected onto the ground (towards the row),
- ``+z``: up (ground-plane normal),
- ``+x = y x z`` (to the right when looking at the row).

Scale is still COLMAP's at this stage; ``parse_row.py`` recovers metres from the
trellis posts and rewrites ``frame.json`` with ``scale_m_per_unit``.

Outputs under ``outputs/<row>/sfm/``: ``sparse/0`` (COLMAP), ``model.npz`` (parsed
model), ``frame.json`` (row frame + scale) and ``trajectory.png``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .geometry import fit_plane_ransac, qvec_to_rotmat, unit

log = logging.getLogger("img2sim.sfm")


def prepare_frames(row: str, step: int = config.FRAME_STEP, size=config.WORK_SIZE, force=False) -> Path:
    """Every ``step``-th source frame at the working size, as JPEG (alpha dropped)."""
    src = config.DATA_ROOT / row
    out = config.row_dir(row) / "frames_half"
    out.mkdir(exist_ok=True)
    files = sorted(src.glob("frame_*.png"))
    if not files:
        raise FileNotFoundError(f"no frames under {src}")
    n = 0
    for i, f in enumerate(files):
        if i % step:
            continue
        dst = out / (f.stem + ".jpg")
        if dst.exists() and not force:
            continue
        Image.open(f).convert("RGB").resize(size, Image.LANCZOS).save(dst, quality=95)
        n += 1
    log.info("%s: %d frames prepared under %s (%d new)", row, len(list(out.glob('*.jpg'))), out, n)
    return out


def run_colmap(row: str, overlap: int = 15, force=False) -> Path:
    """COLMAP sequential SfM over ``frames_half``; returns the ``sparse/0`` directory."""
    rd = config.row_dir(row)
    frames = rd / "frames_half"
    sfm = rd / "sfm"
    sfm.mkdir(exist_ok=True)
    model = sfm / "sparse" / "0"
    if (model / "images.txt").exists() and not force:
        log.info("%s: COLMAP model exists at %s", row, model)
        return model
    db = sfm / "db.db"
    if db.exists():
        db.unlink()
    C = str(config.COLMAP_BIN)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    logf = open(sfm / "colmap.log", "w")

    def run(args):
        log.info("colmap %s", " ".join(args[:1]))
        subprocess.run([C] + args, check=True, stdout=logf, stderr=subprocess.STDOUT, env=env)

    run(["feature_extractor", "--database_path", str(db), "--image_path", str(frames),
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", config.CAMERA_MODEL,
         "--SiftExtraction.max_image_size", "1000", "--SiftExtraction.max_num_features", "8192"])
    run(["sequential_matcher", "--database_path", str(db), "--SequentialMatching.overlap", str(overlap),
         "--SequentialMatching.quadratic_overlap", "1", "--SequentialMatching.loop_detection", "0"])
    (sfm / "sparse").mkdir(exist_ok=True)
    run(["mapper", "--database_path", str(db), "--image_path", str(frames), "--output_path", str(sfm / "sparse"),
         "--Mapper.ba_refine_principal_point", "0", "--Mapper.init_min_tri_angle", "4",
         "--Mapper.abs_pose_min_num_inliers", "15"])
    # keep the largest model as 0
    models = sorted((sfm / "sparse").iterdir(), key=lambda p: (p / "images.bin").stat().st_size if (p / "images.bin").exists() else 0, reverse=True)
    if models and models[0].name != "0":
        tmp = sfm / "sparse" / "_largest"
        models[0].rename(tmp)
        if model.exists():
            model.rename(sfm / "sparse" / "_small")
        tmp.rename(model)
    run(["model_converter", "--input_path", str(model), "--output_path", str(model), "--output_type", "TXT"])
    logf.close()
    return model


def walk_segments(t: np.ndarray, jump_frac: float = 0.1, min_len: int = 20, smooth: int = 15) -> list:
    """[(start, end)] runs of frames that travel one way along the axis coordinate ``t``.

    A run ends at a jump of ``jump_frac`` of the trajectory extent or where the
    direction of travel reverses for at least ``min_len`` frames.
    """
    n = len(t)
    rng = float(t.max() - t.min())
    dt = np.diff(t)
    cuts = {0, n}
    for i in np.flatnonzero(np.abs(dt) > jump_frac * rng):
        cuts.add(int(i) + 1)
    v = np.convolve(dt, np.ones(smooth) / smooth, mode="same")
    sign = np.sign(v)
    sign[sign == 0] = 1
    i = 0
    while i < len(sign):
        j = i
        while j < len(sign) and sign[j] == sign[i]:
            j += 1
        if i > 0 and j - i >= min_len:
            cuts.add(i + 1)
        i = j
    cuts = sorted(cuts)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= min_len]


def forward_pass(model: dict, margin: int = 3) -> dict:
    """The model restricted to one pass along the row.

    Frames where the camera stops, turns back or jumps are dropped: the first
    run of frames travelling one way (``walk_segments``) that covers at least
    80 % of the longest run is kept, without its last ``margin`` frames.
    """
    C = model["C"]
    if len(C) < 40:
        return model
    d = C - C[0]
    u, s, vt = np.linalg.svd(d - d.mean(axis=0), full_matrices=False)
    t = d @ vt[0]
    segments = walk_segments(t)
    if len(segments) <= 1:
        return model
    spans = [abs(t[b - 1] - t[a]) for a, b in segments]
    best = next(k for k, sp in enumerate(spans) if sp >= 0.8 * max(spans))
    a, b = segments[best]
    b = max(a + 20, b - margin)
    log.info("%d passes along the row (spans %s units); keeping pass %d: frames %d-%d of %d",
             len(segments), np.round(spans, 2).tolist(), best + 1, a, b - 1, len(C))
    out = dict(model)
    for k in ("names", "image_ids"):
        out[k] = list(model[k][a:b])
    for k in ("R", "t", "C"):
        out[k] = model[k][a:b]
    tracks, seen = [], np.zeros(len(model["points"]), bool)
    for n, tr in enumerate(model["tracks"]):
        kept = tr[(tr >= a) & (tr < b)] - a
        tracks.append(kept.astype(np.int32))
        seen[n] = len(kept) > 0
    out["tracks"] = [tr for tr, s_ in zip(tracks, seen) if s_]
    out["points"], out["colors"], out["errors"] = model["points"][seen], model["colors"][seen], model["errors"][seen]
    return out


def read_colmap_text(model_dir: Path) -> dict:
    """Parse ``cameras.txt``, ``images.txt`` and ``points3D.txt``.

    Returns a dict with ``camera`` (model, width, height, params), ``names``,
    ``R`` (N,3,3 world->camera), ``t`` (N,3), ``C`` (N,3 centres), ``image_ids``,
    ``points`` (M,3), ``colors`` (M,3), ``errors`` (M,), ``tracks`` (list of
    image-index arrays per point).
    """
    model_dir = Path(model_dir)
    cameras = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cameras[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]),
                              "params": [float(v) for v in p[4:]]}
    if len(cameras) != 1:
        log.warning("expected one shared camera, found %d", len(cameras))
    camera = cameras[min(cameras)]

    images = []
    lines = [l for l in (model_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for k in range(0, len(lines) - 1, 2):
        p = lines[k].split()
        if len(p) < 10:
            continue
        images.append((int(p[0]), [float(v) for v in p[1:5]], [float(v) for v in p[5:8]], p[9]))
    images.sort(key=lambda im: im[3])
    id_to_index = {im[0]: i for i, im in enumerate(images)}
    names = [im[3] for im in images]
    R = np.stack([qvec_to_rotmat(im[1]) for im in images])
    t = np.array([im[2] for im in images])
    C = np.einsum("nji,nj->ni", R, -t)  # -R^T t

    pts, cols, errs, tracks = [], [], [], []
    for line in (model_dir / "points3D.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        pts.append([float(v) for v in p[1:4]])
        cols.append([int(v) for v in p[4:7]])
        errs.append(float(p[7]))
        tr = [int(v) for v in p[8::2]]
        tracks.append(np.array([id_to_index[i] for i in tr if i in id_to_index], dtype=np.int32))
    return {"camera": camera, "names": names, "image_ids": [im[0] for im in images],
            "R": R, "t": t, "C": C, "points": np.array(pts), "colors": np.array(cols, dtype=np.uint8),
            "errors": np.array(errs), "tracks": tracks}


def intrinsics(camera: dict):
    """(K, dist) of a COLMAP camera: OPENCV, PINHOLE, SIMPLE_RADIAL or SIMPLE_PINHOLE."""
    p = camera["params"]
    m = camera["model"]
    if m == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        dist = np.array([k1, k2, p1, p2])
    elif m == "PINHOLE":
        fx, fy, cx, cy = p
        dist = np.zeros(4)
    elif m == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        fx = fy = f
        dist = np.array([k1, 0, 0, 0])
    elif m == "SIMPLE_PINHOLE":
        f, cx, cy = p
        fx = fy = f
        dist = np.zeros(4)
    else:
        raise ValueError(f"unsupported camera model {m}")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    return K, dist


def estimate_row_frame(model: dict) -> dict:
    """The row frame (see module docstring) from the sparse model.

    The ground plane is fitted by RANSAC to the sparse points with the camera
    "down" axis as a hint; the viewing direction decides the in-plane axes.
    Returns a dict with ``R`` (3x3) and ``t`` (3) such that
    ``x_row = R @ x_sfm + t``, and the camera height in SfM units.
    """
    R, C, pts = model["R"], model["C"], model["points"]
    # camera axes in world coordinates: rows of R are the camera x, y (down), z (forward) axes
    down = unit(R[:, 1, :].mean(axis=0))
    forward = R[:, 2, :].mean(axis=0)
    # scene scale proxy: median distance from cameras to their points
    dists = []
    for i in range(0, len(C), max(1, len(C) // 50)):
        d = np.linalg.norm(pts - C[i], axis=1)
        dists.append(np.median(d))
    scale_proxy = float(np.median(dists))
    good = model["errors"] < np.percentile(model["errors"], 90)
    cand = pts[good]
    # ground candidates: below the cameras along the down axis
    rel = cand - C.mean(axis=0)
    below = (rel @ down) > 0.15 * scale_proxy
    cand = cand[below] if below.sum() > 500 else cand
    normal, d, inl = fit_plane_ransac(cand, threshold=0.01 * scale_proxy, iterations=600,
                                      normal_hint=-down, max_tilt_deg=30.0)
    up = unit(normal)  # points towards the cameras (hint was -down)
    # cameras must be above the plane
    heights = C @ up + d
    if np.median(heights) < 0:
        up, d, heights = -up, -d, -heights
    fwd_h = unit(forward - np.dot(forward, up) * up)
    ey = fwd_h
    ex = unit(np.cross(ey, up))
    ez = up
    Rrow = np.stack([ex, ey, ez])  # rows: new axes expressed in sfm coords
    origin = C[0] - heights[0] * up
    t = -Rrow @ origin
    # direction of travel along x
    traj = (C - C[0]) @ ex
    walk_sign = 1.0 if traj[-1] >= traj[0] else -1.0
    return {"R": Rrow.tolist(), "t": t.tolist(), "camera_height_units": float(np.median(heights)),
            "ground_inliers": int(inl.sum()), "scale_proxy_units": scale_proxy,
            "walk_sign": walk_sign, "scale_m_per_unit": None}


def save_model(row: str, model: dict, frame: dict) -> None:
    """Write ``model.npz`` and ``frame.json`` under ``outputs/<row>/sfm/``."""
    sfm = config.row_dir(row) / "sfm"
    np.savez_compressed(sfm / "model.npz", names=np.array(model["names"]), R=model["R"], t=model["t"], C=model["C"],
                        points=model["points"], colors=model["colors"], errors=model["errors"],
                        tracks=np.array(model["tracks"], dtype=object), camera=json.dumps(model["camera"]))
    (sfm / "frame.json").write_text(json.dumps(frame, indent=2))


def load_model(row: str) -> tuple[dict, dict]:
    """Read ``model.npz`` and ``frame.json`` back: ``(model, frame)``."""
    sfm = config.row_dir(row) / "sfm"
    z = np.load(sfm / "model.npz", allow_pickle=True)
    model = {k: z[k] for k in ("R", "t", "C", "points", "colors", "errors")}
    model["names"] = [str(n) for n in z["names"]]
    model["tracks"] = list(z["tracks"])
    model["camera"] = json.loads(str(z["camera"]))
    frame = json.loads((sfm / "frame.json").read_text())
    return model, frame


def row_transform(frame: dict) -> np.ndarray:
    """4x4 transform sfm -> row frame, in metres when the scale is known."""
    R = np.array(frame["R"])
    t = np.array(frame["t"])
    s = frame.get("scale_m_per_unit") or 1.0
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = s * t
    return T


def plot_trajectory(row: str, model: dict, frame: dict) -> Path:
    """Top and side views of the sparse points and the camera path, in the row frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = row_transform(frame)
    C = model["C"] @ T[:3, :3].T + T[:3, 3]
    P = model["points"] @ T[:3, :3].T + T[:3, 3]
    s = frame.get("scale_m_per_unit") or 1.0
    lim = 8.0 * s if frame.get("scale_m_per_unit") else 3.0 * frame["scale_proxy_units"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    sel = (np.abs(P[:, 1]) < lim) & (P[:, 2] > -0.2 * lim) & (P[:, 2] < lim)
    ax[0].scatter(P[sel, 0], P[sel, 1], s=0.2, c=model["colors"][sel] / 255.0)
    ax[0].plot(C[:, 0], C[:, 1], "r-", lw=1)
    ax[0].set_aspect("equal"); ax[0].set_title(f"{row}: top view (row frame, x along row)")
    ax[1].scatter(P[sel, 0], P[sel, 2], s=0.2, c=model["colors"][sel] / 255.0)
    ax[1].plot(C[:, 0], C[:, 2], "r-", lw=1)
    ax[1].set_aspect("equal"); ax[1].set_title("side view")
    out = config.row_dir(row) / "sfm" / "trajectory.png"
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    return out


def run(row: str, force=False) -> dict:
    """Stage A for one row; returns the row frame."""
    prepare_frames(row)
    model_dir = run_colmap(row, force=force)
    model = read_colmap_text(model_dir)
    n_frames = len(list((config.row_dir(row) / "frames_half").glob("*.jpg")))
    log.info("%s: %d/%d frames registered, %d points, camera %s %s", row, len(model["names"]), n_frames,
             len(model["points"]), model["camera"]["model"], np.round(model["camera"]["params"], 3))
    frame = estimate_row_frame(model)
    model = forward_pass(model)
    frame = estimate_row_frame(model)
    log.info("%s: camera height %.3f units, ground inliers %d, walk sign %+d", row,
             frame["camera_height_units"], frame["ground_inliers"], int(frame["walk_sign"]))
    save_model(row, model, frame)
    plot_trajectory(row, model, frame)
    return frame
