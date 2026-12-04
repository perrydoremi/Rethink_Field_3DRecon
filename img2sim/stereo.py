"""Stage B: dense depth for every registered frame with FoundationStereo on pseudo-stereo pairs.

The camera moves along the row, so two frames a few steps apart form a stereo
pair with a mostly lateral baseline. For every registered frame a later frame is
chosen whose baseline is a fixed fraction of the frame's median scene depth
(``target_ratio``, 0.09: an 18 cm baseline 2 m from the row), the pair is
stereo-rectified with the SfM poses and intrinsics (OpenCV), and FoundationStereo
(ViT-L, 23-51-11) predicts the left disparity. ``fuse.py`` turns the disparity
into depth with the rectified focal length and the baseline, in SfM units.

Outputs under ``outputs/<row>/stereo/``: ``pairs/<key>/{left,right,valid}.png``,
``pairs/<key>/meta.json`` (rectified left camera: ``R_wl`` world->left rotation,
``C_l`` centre, ``K`` and ``baseline``), ``pairs/<key>/disp.npy`` and
``manifest.json`` for the inference script.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import config, sfm
from .geometry import rotation_angle_deg

log = logging.getLogger("img2sim.stereo")


def frame_depths(model: dict) -> np.ndarray:
    """Median depth (SfM units) of the triangulated points seen by each frame."""
    n = len(model["names"])
    per_frame = [[] for _ in range(n)]
    pts = model["points"]
    for k, tr in enumerate(model["tracks"]):
        for i in tr:
            per_frame[i].append(k)
    depths = np.full(n, np.nan)
    for i in range(n):
        if per_frame[i]:
            P = pts[per_frame[i]] @ model["R"][i].T + model["t"][i]
            depths[i] = np.median(P[:, 2])
    # frames without points take the depth of their neighbours
    ok = ~np.isnan(depths)
    depths[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), depths[ok])
    return depths


def select_pairs(model: dict, target_ratio: float = 0.09, max_gap: int = 14,
                 max_rot_deg: float = 12.0, max_forward_frac: float = 0.5) -> list:
    """(i, j) frame-index pairs: every registered frame with its best partner.

    The partner is the frame among the next ``max_gap`` whose baseline is nearest
    ``target_ratio`` x the median depth. Partners that rotate more than
    ``max_rot_deg`` or move mostly along the optical axis are rejected.
    """
    R, C = model["R"], model["C"]
    depths = frame_depths(model)
    pairs = []
    for i in range(len(C)):
        best, best_err = None, np.inf
        for j in range(i + 1, min(len(C), i + max_gap + 1)):
            b = C[j] - C[i]
            dist = np.linalg.norm(b)
            if dist < 1e-9:
                continue
            b_cam = R[i] @ b  # baseline in camera-i coordinates
            if abs(b_cam[2]) > max_forward_frac * dist:
                continue
            if rotation_angle_deg(R[j] @ R[i].T) > max_rot_deg:
                continue
            err = abs(dist / depths[i] - target_ratio)
            if err < best_err:
                best, best_err = j, err
        if best is not None and best_err < 0.5 * target_ratio:
            pairs.append((i, best))
    log.info("%d frames paired (of %d registered)", len(pairs), len(C))
    return pairs


def rectify_pair(K, dist, size, Ri, ti, Rj, tj):
    """Stereo-rectify frames i and j: the remap grids, the rectified left camera and the baseline.

    OpenCV convention: ``X_j = R_rel X_i + t_rel``. After rectification both
    cameras share the rotation ``R1 @ Ri`` (world -> rectified) up to the pure
    x-translation ``baseline``. The frame with the smaller rectified x is the
    left image, the one FoundationStereo predicts disparity for.
    """
    W, H = size
    R_rel = Rj @ Ri.T
    t_rel = tj - R_rel @ ti
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, dist, K, dist, (W, H), R_rel, t_rel,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=1.0, newImageSize=(W, H))
    K_new = P1[:, :3].copy()
    # rectified camera-j centre in the rectified-i frame
    Ci = -Ri.T @ ti
    Cj = -Rj.T @ tj
    cj_rect = R1 @ Ri @ (Cj - Ci)
    baseline = float(abs(cj_rect[0]))
    if abs(cj_rect[1]) > 0.05 * baseline or abs(cj_rect[2]) > 0.05 * baseline:
        log.debug("rectification residual: %s", cj_rect)
    left_is_i = cj_rect[0] > 0  # j lies at +x of i -> i is the left camera
    map_i = cv2.initUndistortRectifyMap(K, dist, R1, P1, (W, H), cv2.CV_32FC1)
    map_j = cv2.initUndistortRectifyMap(K, dist, R2, P2, (W, H), cv2.CV_32FC1)
    if left_is_i:
        R_wl = R1 @ Ri
        C_l = Ci
        maps = (map_i, map_j)
    else:
        R_wl = R2 @ Rj
        C_l = Cj
        maps = (map_j, map_i)
    return {"maps": maps, "K": K_new, "baseline": baseline, "R_wl": R_wl, "C_l": C_l, "left_is_i": bool(left_is_i),
            "residual": cj_rect.tolist()}


def write_pairs(row: str, model: dict, pairs: list, force=False) -> Path:
    """Rectified left/right images, validity masks and metadata for every pair; the manifest for fs_infer."""
    rd = config.row_dir(row)
    frames = rd / "frames_half"
    stereo_dir = rd / "stereo"
    out = stereo_dir / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    K, dist = sfm.intrinsics(model["camera"])
    size = (model["camera"]["width"], model["camera"]["height"])
    ones = np.full((size[1], size[0]), 255, np.uint8)
    manifest = []
    for i, j in pairs:
        key = f"{Path(model['names'][i]).stem}__{Path(model['names'][j]).stem}"
        pd = out / key
        pd.mkdir(exist_ok=True)
        entry = {"left": str(pd / "left.png"), "right": str(pd / "right.png"), "disp": str(pd / "disp.npy"),
                 "vis": str(pd / "vis.jpg"), "key": key}
        manifest.append(entry)
        if (pd / "meta.json").exists() and not force:
            continue
        rect = rectify_pair(K, dist, size, model["R"][i], model["t"][i], model["R"][j], model["t"][j])
        img_i = cv2.imread(str(frames / model["names"][i]))
        img_j = cv2.imread(str(frames / model["names"][j]))
        imgs = (img_i, img_j) if rect["left_is_i"] else (img_j, img_i)
        left = cv2.remap(imgs[0], *rect["maps"][0], cv2.INTER_LINEAR)
        right = cv2.remap(imgs[1], *rect["maps"][1], cv2.INTER_LINEAR)
        valid = cv2.remap(ones, *rect["maps"][0], cv2.INTER_NEAREST)
        cv2.imwrite(str(pd / "left.png"), left)
        cv2.imwrite(str(pd / "right.png"), right)
        cv2.imwrite(str(pd / "valid.png"), valid)
        meta = {"frame_i": model["names"][i], "frame_j": model["names"][j], "left_frame": model["names"][i if rect["left_is_i"] else j],
                "left_index": int(i if rect["left_is_i"] else j), "K": rect["K"].tolist(), "baseline_units": rect["baseline"],
                "R_wl": rect["R_wl"].tolist(), "C_l": rect["C_l"].tolist(), "residual": rect["residual"],
                "size": list(size)}
        (pd / "meta.json").write_text(json.dumps(meta, indent=1))
    (stereo_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("%s: %d rectified pairs under %s", row, len(manifest), out)
    return stereo_dir / "manifest.json"


def run_foundation_stereo(manifest: Path, scale: float = 1.0, iters: int = 32, overwrite: bool = False) -> None:
    """FoundationStereo over the manifest, in a subprocess (existing disparities are kept unless ``overwrite``)."""
    script = config.PROJECT_ROOT / "scripts" / "fs_infer.py"
    cmd = [str(config.FOUNDATION_STEREO_PYTHON), str(script), "--manifest", str(manifest),
           "--ckpt", str(config.FOUNDATION_STEREO_CKPT), "--scale", str(scale), "--iters", str(iters)] + (["--overwrite"] if overwrite else [])
    log.info("running FoundationStereo: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run(row: str, force=False) -> Path:
    """Stage B for one row; returns the manifest path."""
    model, frame = sfm.load_model(row)
    pairs = select_pairs(model)
    manifest = write_pairs(row, model, pairs, force=force)
    run_foundation_stereo(manifest, overwrite=force)
    return manifest
