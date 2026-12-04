"""Stage D: the fused cloud -> trellis posts, metric scale, trunks and per-tree statistics.

Steps (all on the row-frame cloud, see ``fuse.py``):

1. **Straighten.** The trunk ridge (``y``) and the ground level (``z``) are
   fitted along the row and subtracted, so the row is straight and its ground flat.
2. **Row line.** Points at trunk height form a ridge in ``y``; its peak is the
   row line ``y_row``.
3. **Posts.** Vertical columns in the row band that are tall, of constant
   radius, and either thicker than a trunk or grey (weathered wood against
   brown bark). The metric scale is ``POST_HEIGHT_M / median post height``
   (without posts: the camera height is taken as ``ROUGH_CAMERA_HEIGHT_M``).
4. **Trunks.** Peaks of the along-row histogram of near-ground points, at
   least ``MIN_TREE_SPACING_M`` apart, outside the posts.
5. **Trees.** Every point in the band is assigned to the nearest trunk
   (Voronoi along the row); per tree: height, canopy widths, lean, vertical,
   radial and azimuthal occupancy profiles and a primary-branch count from
   the clusters crossing a cylindrical shell around the trunk axis.
6. **Wires.** Peaks of the height histogram of points on the row line away
   from trunks and posts, matched to the nominal trellis wire heights.

Outputs under ``outputs/<row>/fused/``: ``cloud.ply`` (metres), ``row.json``
(scale, row line, posts, wires, trees, distance to the next row, sun
direction) and ``row_parse.png``.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from scipy import ndimage

from . import config, sfm, treestats
from .fuse import ROUGH_CAMERA_HEIGHT_M
from .geometry import read_ply_xyzrgb, write_ply

log = logging.getLogger("img2sim.parse_row")

# All distances are in metres.
MIN_TREE_SPACING_M = 0.6       # two tree columns closer than this along the row are one tree
BAND_HALF_WIDTH_M = 0.35       # across-row half width of the trellis band
TREE_HALF_WIDTH_M = 1.1        # across-row half width of the points assigned to trees
POST_MIN_HEIGHT_M = 0.8 * config.POST_HEIGHT_M   # a post column is followed up to at least this height
# A post seen from one side measures 0.65 to 0.85 of its radius; a grey column must measure at least half of it.
POST_MIN_RADIUS_M = 0.25 * config.POST_DIAMETER_M
POST_MAX_SATURATION = 0.075    # weathered posts are grey (0.03-0.07); bark is brown (0.08-0.2)
SHELL_RADIUS_M = (0.12, 0.22)  # shell on which primary branches are counted
PROFILE_BINS = 20


def _hist_peaks(values, bins, smooth=1.0, min_prom_frac=0.15, min_sep_bins=3):
    """Peaks of a smoothed histogram: (centres, heights) sorted by position."""
    h, edges = np.histogram(values, bins=bins)
    hs = ndimage.gaussian_filter1d(h.astype(float), smooth)
    centres = 0.5 * (edges[:-1] + edges[1:])
    peaks = []
    thr = min_prom_frac * hs.max() if hs.max() > 0 else 0
    for i in range(1, len(hs) - 1):
        if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > thr:
            peaks.append(i)
    # enforce separation: keep the higher of two close peaks
    kept = []
    for i in peaks:
        if kept and i - kept[-1] < min_sep_bins:
            if hs[i] > hs[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)
    return centres[kept], hs[kept]


def _brightness(colors):
    """HSV value and saturation (0 to 1) of RGB colours."""
    c = np.asarray(colors, dtype=float) / 255.0
    v = c.max(axis=1)
    s = (c.max(axis=1) - c.min(axis=1)) / np.maximum(c.max(axis=1), 1e-6)
    return v, s


def _ridge_polynomial(xs, ys, deg):
    """Polynomial through bin ridges, robust to a bin that locked onto something else."""
    coeffs = np.polyfit(xs, ys, deg)
    res = np.abs(ys - np.polyval(coeffs, xs))
    good = res < max(0.15, 2.5 * np.median(res))
    if good.sum() >= deg + 3:
        coeffs = np.polyfit(xs[good], ys[good], deg)
    return coeffs


def _to_units(coeffs_m, s, deg):
    """A polynomial y[m](x[m]) as y[u](x[u]) with x = x_u * s."""
    return np.array([coeffs_m[k] * s ** (deg - k) / s for k in range(deg + 1)])


def straighten(P, s_rough, bins_m: float = 1.5, deg: int = 2):
    """Unbend the cloud: a real row is straight and its ground flat.

    The trunk ridge (y) and the ground level (z) are located in bins along the
    row, fitted with polynomials of degree ``deg`` and subtracted from every
    point; a bow under 0.08 m is left as it is. Returns the unbent cloud and
    the two polynomials in SfM units (highest power first), each with zero mean
    over the row so the row line and the ground plane keep their places.
    """
    z = P[:, 2] * s_rough
    y = P[:, 1] * s_rough
    x = P[:, 0] * s_rough
    zero = [0.0] * (deg + 1)
    sel_y = (z > 0.15) & (z < 0.6) & (y > 0.5) & (y < 4.5)
    sel_z = (np.abs(z) < 0.8) & (y > 0.3) & (y < 4.0)
    xs_y, ys_y, xs_z, ys_z = [], [], [], []
    for lo in np.arange(x.min(), x.max(), bins_m):
        in_bin = (x >= lo) & (x < lo + bins_m)
        m = sel_y & in_bin
        if m.sum() >= 300:
            centres, heights = _hist_peaks(y[m], bins=np.arange(0.5, 4.5, 0.04), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
            if len(centres):
                xs_y.append(lo + 0.5 * bins_m); ys_y.append(float(centres[0]))
        m = sel_z & in_bin
        if m.sum() >= 300:
            centres, heights = _hist_peaks(z[m], bins=np.arange(-0.8, 0.8, 0.02), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
            if len(centres):
                xs_z.append(lo + 0.5 * bins_m); ys_z.append(float(centres[np.argmax(heights)]))
    Pu = P.copy()
    out = {"y": zero, "z": zero}
    for key, xs, ys, col in (("y", xs_y, ys_y, 1), ("z", xs_z, ys_z, 2)):
        if len(xs) < deg + 3:
            continue
        xs, ys = np.array(xs), np.array(ys)
        coeffs = _ridge_polynomial(xs, ys, deg)
        bow = float(np.ptp(np.polyval(coeffs, xs)))
        if bow < 0.08:
            continue
        cu = _to_units(coeffs, s_rough, deg)
        mean_u = float(np.mean(np.polyval(cu, P[:, 0])))
        Pu[:, col] -= np.polyval(cu, P[:, 0]) - mean_u
        cu[-1] -= mean_u
        out[key] = cu.tolist()
        log.info("straightened the row in %s: %s bowed by %.2f m over %.0f m (%d bins)", key,
                 "trunk ridge" if key == "y" else "ground", bow, np.ptp(xs), len(xs))
    return Pu, out


def row_line(P, s_rough):
    """``y`` of the trellis line from points at trunk height on the camera's near side."""
    z = P[:, 2] * s_rough
    sel = (z > 0.15) & (z < 0.6) & (P[:, 1] * s_rough > 0.5) & (P[:, 1] * s_rough < 4.5)
    y = P[sel, 1] * s_rough
    centres, heights = _hist_peaks(y, bins=np.arange(0.5, 4.5, 0.04), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
    if len(centres) == 0:
        raise RuntimeError("no row ridge found")
    y_row = float(centres[0])  # the nearest ridge is the row the camera moves along
    return y_row / s_rough


def column_candidates(P, y_row_u, s, z_lo=0.25, z_hi=2.2, bin_m=0.02):
    """x positions where many points stack vertically inside the band."""
    z = P[:, 2] * s
    band = (np.abs(P[:, 1] - y_row_u) * s < BAND_HALF_WIDTH_M) & (z > z_lo) & (z < z_hi)
    x = P[band, 0] * s
    centres, heights = _hist_peaks(x, bins=np.arange(x.min() - 0.1, x.max() + 0.1, bin_m), smooth=1.5,
                                   min_prom_frac=0.08, min_sep_bins=int(MIN_TREE_SPACING_M / bin_m))
    return centres / s, heights


def column_profile(P, C, x0_u, y_row_u, s, r_max_m=0.14, z_max_m=4.5):
    """Axis, top, radius profile and brightness of the vertical column at x0 (inputs in units, outputs in m)."""
    dx = (P[:, 0] - x0_u) * s
    dy = (P[:, 1] - y_row_u) * s
    z = P[:, 2] * s
    sel = (np.abs(dx) < 0.3) & (np.abs(dy) < 0.3) & (z > 0.1) & (z < z_max_m)
    if sel.sum() < 30:
        return None
    pts = np.stack([dx[sel], dy[sel], z[sel]], 1)
    col = C[sel]
    # axis: median x,y per 0.25 m height bin, points within r_max of the running centre
    cx, cy = np.median(pts[pts[:, 2] < 0.6, 0]) if (pts[:, 2] < 0.6).sum() > 5 else 0.0, \
        np.median(pts[pts[:, 2] < 0.6, 1]) if (pts[:, 2] < 0.6).sum() > 5 else 0.0
    bins = np.arange(0.1, z_max_m + 0.25, 0.25)
    radii, counts, centres = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pts[:, 2] >= lo) & (pts[:, 2] < hi) & (np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < r_max_m)
        if m.sum() < 5:
            radii.append(np.nan); counts.append(int(m.sum())); centres.append((cx, cy))
            continue
        ncx, ncy = np.median(pts[m, 0]), np.median(pts[m, 1])
        r = np.hypot(pts[m, 0] - ncx, pts[m, 1] - ncy)
        radii.append(float(np.percentile(r, 70)))
        counts.append(int(m.sum()))
        centres.append((float(ncx), float(ncy)))
        cx, cy = 0.7 * cx + 0.3 * ncx, 0.7 * cy + 0.3 * ncy
    radii = np.array(radii); counts = np.array(counts)
    core = np.hypot(pts[:, 0] - centres[0][0], pts[:, 1] - centres[0][1]) < r_max_m
    filled = counts >= 5
    top = float(bins[:-1][filled].max() + 0.25) if filled.any() else 0.0
    # contiguous filled bins from the bottom
    run = 0
    for f in filled:
        if not f:
            break
        run += 1
    top_contig = float(bins[run]) if run else 0.0
    if run:
        zc = pts[core, 2]
        zc = zc[zc < bins[run] + 0.25]
        if len(zc) > 5:
            top_contig = float(np.percentile(zc, 99.5))
    v, sat = _brightness(col[core]) if core.sum() else (np.array([0.0]), np.array([1.0]))
    return {"x_u": float(x0_u), "top_m": top, "top_contig_m": top_contig, "radius_m": radii.tolist(),
            "radius_med_m": float(np.nanmedian(radii[filled])) if filled.any() else np.nan,
            "radius_cv": float(np.nanstd(radii[filled]) / max(np.nanmean(radii[filled]), 1e-6)) if filled.sum() > 2 else np.nan,
            "brightness": float(np.median(v)), "saturation": float(np.median(sat)), "n_core": int(core.sum()),
            "base_xy_m": [float(centres[0][0]), float(centres[0][1])]}


def detect_posts(P, C, y_row_u, s_rough):
    """Posts among the vertical columns: ``(posts, profiles of all columns)``."""
    xs, heights = column_candidates(P, y_row_u, s_rough, z_lo=0.8, z_hi=2.0, bin_m=0.02)
    profiles = []
    for x0 in xs:
        pr = column_profile(P, C, x0, y_row_u, s_rough)
        if pr is None:
            continue
        # branchiness: points in the annulus 0.25-0.6 m around the column between 1 and 2 m
        dx = (P[:, 0] - x0) * s_rough
        dy = (P[:, 1] - y_row_u) * s_rough
        z = P[:, 2] * s_rough
        r = np.hypot(dx, dy)
        ann = (r > 0.25) & (r < 0.6) & (z > 1.0) & (z < 2.0)
        core = (r < 0.12) & (z > 1.0) & (z < 2.0)
        pr["branchiness"] = float(ann.sum() / max(core.sum(), 1))
        profiles.append(pr)
    if not profiles:
        return [], profiles
    posts = []
    for p in profiles:
        tall = p["top_contig_m"] >= POST_MIN_HEIGHT_M
        thick = p["radius_med_m"] >= POST_MIN_RADIUS_M
        very_thick = p["radius_med_m"] >= 0.055
        constant = p["radius_cv"] < 0.3
        grey = p["saturation"] < POST_MAX_SATURATION
        clean = p["branchiness"] < 2.0
        p["post_score"] = int(sum([thick, constant, grey, clean])) + int(tall)
        # a post is a tall column of constant radius: clearly thicker than any trunk, or
        # trunk-thick but weathered grey (bark is never below 0.07 saturation)
        if tall and constant and (very_thick or (thick and grey)):
            posts.append(p)
    return posts, profiles


def metric_scale(posts, frame, s_rough):
    """Metres per SfM unit from the median post height (without posts: from the assumed camera height), and its source."""
    if len(posts) >= 1:
        tops = np.array([p["top_contig_m"] for p in posts]) / s_rough  # back to units
        scale = config.POST_HEIGHT_M / float(np.median(tops))
        src = f"posts ({len(posts)}): tops {np.round(tops * scale, 2).tolist()} m"
    else:
        scale = ROUGH_CAMERA_HEIGHT_M / frame["camera_height_units"]
        src = "camera height fallback"
    return float(scale), src


def detect_trunks(P, C, y_row_u, s, posts):
    """Trunk positions: along-row peaks of the near-ground band points, posts and grey wood removed."""
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s
    v, sat = _brightness(C)
    keep = ~((sat < POST_MAX_SATURATION) & (v > 0.35))
    for p in posts:
        keep &= np.hypot(x - p["x_u"] * s - p["base_xy_m"][0], y - p["base_xy_m"][1]) > config.POST_DIAMETER_M
    xs, heights = column_candidates(P[keep], y_row_u, s, z_lo=0.12, z_hi=0.6, bin_m=0.02)
    return [float(x0) for x0 in xs]


def tree_statistics(P, C, trunks_u, posts, y_row_u, s, wires_m):
    """Per-tree measurements in metres (``treestats.describe``) on the band points nearest each trunk.

    Posts, the diagonal anchors and the wires are grey and thin; grey points
    (low saturation) and thin slabs at the wire heights are left out, as is the
    ground (``treestats.MIN_Z_M``).
    """
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s; z = P[:, 2] * s
    tx = np.sort(np.array(trunks_u) * s)
    v, sat = _brightness(C)
    grey = (sat < POST_MAX_SATURATION) & (v > 0.35)
    excl = grey.copy()
    for p in posts:
        excl |= (np.hypot(x - p["x_u"] * s - p["base_xy_m"][0], y - p["base_xy_m"][1]) < 0.12)
    for wz in wires_m:
        excl |= (np.abs(z - wz) < 0.025) & (np.abs(y) < 0.06)
    band = (np.abs(y) < TREE_HALF_WIDTH_M) & (z > -0.4) & (z < 6.0) & (~excl)
    xb, yb, zb = x[band], y[band], z[band]
    cb = C[band]
    owner = np.searchsorted(0.5 * (tx[1:] + tx[:-1]), xb)  # Voronoi along the row
    trees = []
    for k, x0 in enumerate(tx):
        m = owner == k
        lo = 0.5 * (tx[k - 1] + x0) if k > 0 else x0 - 0.8
        hi = 0.5 * (tx[k + 1] + x0) if k + 1 < len(tx) else x0 + 0.8
        m &= (xb > lo) & (xb < hi)
        # the local ground: the densest height among the low points around this trunk, so a
        # residual bow of the reconstruction never leaves grass inside the tree statistics
        low = m & (np.abs(zb) < 0.35)
        z_ground = 0.0
        if low.sum() > 50:
            h, edges = np.histogram(zb[low], bins=np.arange(-0.35, 0.36, 0.02))
            z_ground = float(0.5 * (edges[np.argmax(h)] + edges[np.argmax(h) + 1]))
        m &= (zb - z_ground) > treestats.MIN_Z_M
        if m.sum() < 100:
            continue
        d = treestats.describe(xb[m], yb[m], zb[m] - z_ground, float(x0), 0.0)
        d.update({"x_m": d["base"][0], "y_m": d["base"][1], "trunk_x_hist_m": float(x0), "z_ground_m": z_ground,
                  "mean_rgb": np.round(cb[m].mean(axis=0)).astype(int).tolist()})
        trees.append(d)
    return trees


def detect_wires(P, trunks_u, posts, y_row_u, s):
    """Heights of the trellis wires: peaks of the height histogram on the row line between trees."""
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s; z = P[:, 2] * s
    far = np.ones(len(P), bool)
    for t in trunks_u:
        far &= np.abs(x - t * s) > 0.3
    for p in posts:
        far &= np.abs(x - p["x_u"] * s) > 0.3
    z_hi = min(3.3, config.POST_HEIGHT_M)  # wires hang no higher than the post tops
    sel = far & (np.abs(y) < 0.08) & (z > 0.4) & (z < z_hi)
    if sel.sum() < 50:
        return []
    centres, heights = _hist_peaks(z[sel], bins=np.arange(0.4, z_hi, 0.02), smooth=1.0, min_prom_frac=0.25, min_sep_bins=10)
    wires = []
    for c, h in sorted(zip(centres, heights), key=lambda t: -t[1]):
        if any(abs(w["z_m"] - c) < 0.25 for w in wires):
            continue
        nearest = min(config.WIRE_HEIGHTS_M, key=lambda w: abs(w - c))
        wires.append({"z_m": float(c), "nominal_m": nearest, "count": float(h)})
        if len(wires) == 4:
            break
    return sorted(wires, key=lambda w: w["z_m"])


def row_spacing(P, y_row_u, s, default=4.8) -> float:
    """Distance to the next row: the next ridge of trunk-height points beyond this row."""
    z = P[:, 2] * s
    y = (P[:, 1] - y_row_u) * s
    sel = (z > 0.15) & (z < 0.6) & (y > 2.0) & (y < 8.0)
    if sel.sum() < 200:
        return default
    centres, heights = _hist_peaks(y[sel], bins=np.arange(2.0, 8.0, 0.05), smooth=1.5, min_prom_frac=0.3, min_sep_bins=10)
    if len(centres) == 0:
        return default
    best = centres[np.argmax(heights)]
    return float(best) if 3.0 < best < 7.0 else default


def estimate_sun(P, C, posts, y_row_u, s):
    """Sun azimuth (deg from +x towards +y) and elevation from the shadows the posts cast on the ground.

    Dark ground points within 6 m of a post are counted in narrow strips along
    rays from the post base; the darkest ray is the shadow direction and its
    length gives the elevation through the post height.
    """
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s; z = P[:, 2] * s
    v, _ = _brightness(C)
    ground = (z > -0.05) & (z < 0.06)
    if ground.sum() < 1000 or not posts:
        return None
    v_med = np.median(v[ground])
    estimates = []
    for p in posts:
        bx, by = p["x_u"] * s + p["base_xy_m"][0], p["base_xy_m"][1]
        near = ground & (np.hypot(x - bx, y - by) < 6.0)
        dark = near & (v < 0.72 * v_med)
        if dark.sum() < 50:
            continue
        dx, dy = x[dark] - bx, y[dark] - by
        ang = np.degrees(np.arctan2(dy, dx)) % 360
        dist = np.hypot(dx, dy)
        best, best_n, best_len = None, 0, 0.0
        for th in np.arange(0, 360, 2.0):
            d = (ang - th + 180) % 360 - 180
            strip = (np.abs(np.radians(d)) * dist < 0.25) & (dist > 0.3)
            n = int(strip.sum())
            if n > best_n:
                best, best_n, best_len = th, n, float(np.percentile(dist[strip], 95))
        if best is not None and best_len > 0.5:
            estimates.append((best, best_len))
    if not estimates:
        return None
    shadow_az = float(np.median([e[0] for e in estimates]))
    length = float(np.median([e[1] for e in estimates]))
    elevation = float(np.degrees(np.arctan2(config.POST_HEIGHT_M, length)))
    return {"azimuth_deg": (shadow_az + 180.0) % 360.0, "elevation_deg": elevation,
            "shadow_length_m": length, "n_posts": len(estimates)}


def parse(row: str) -> dict:
    """Stage D for one row; returns the content of ``row.json``."""
    rd = config.row_dir(row)
    model, frame = sfm.load_model(row)
    P, C = read_ply_xyzrgb(rd / "fused" / "cloud_units.ply")
    s_rough = ROUGH_CAMERA_HEIGHT_M / frame["camera_height_units"]
    P, straighten_coeffs = straighten(P, s_rough)
    frame["straighten_units"] = straighten_coeffs["y"]
    frame["straighten_z_units"] = straighten_coeffs["z"]
    y_row_u = row_line(P, s_rough)
    log.info("%s: row line at y = %.3f units (%.2f m rough)", row, y_row_u, y_row_u * s_rough)
    posts, profiles = detect_posts(P, C, y_row_u, s_rough)
    scale, src = metric_scale(posts, frame, s_rough)
    log.info("%s: scale %.4f m/unit from %s; camera height %.2f m", row, scale, src, frame["camera_height_units"] * scale)
    frame["scale_m_per_unit"] = scale
    frame["scale_source"] = src
    frame["y_row_units"] = float(y_row_u)
    (rd / "sfm" / "frame.json").write_text(json.dumps(frame, indent=2))
    # redo the columns and analyse the row at the final scale
    s = scale
    posts, profiles = detect_posts(P, C, y_row_u, s)
    trunks = detect_trunks(P, C, y_row_u, s, posts)
    wires = detect_wires(P, trunks, posts, y_row_u, s)
    trees = tree_statistics(P, C, trunks, posts, y_row_u, s, [w["z_m"] for w in wires])
    spacing = row_spacing(P, y_row_u, s)
    sun = estimate_sun(P, C, posts, y_row_u, s)
    # metric cloud in the row frame with the row line at y = 0 and the first tree at x = 0
    x0_u = trees[0]["x_m"] / s if trees else 0.0
    frame["x0_units"] = float(x0_u)
    (rd / "sfm" / "frame.json").write_text(json.dumps(frame, indent=2))
    Pm = (P - np.array([x0_u, y_row_u, 0.0])) * scale
    write_ply(rd / "fused" / "cloud.ply", Pm, C)
    for t in trees:
        t["x_m"] -= x0_u * s
    posts_out = [{"x_m": (p["x_u"] - x0_u) * s + p["base_xy_m"][0], "y_m": p["base_xy_m"][1], "top_m": p["top_contig_m"],
                  "radius_m": p["radius_med_m"], "brightness": p["brightness"]} for p in posts]
    out = {"row": row, "scale_m_per_unit": scale, "scale_source": src, "y_row_units": float(y_row_u),
           "x0_units": float(x0_u), "camera_height_m": frame["camera_height_units"] * s,
           "posts": posts_out, "wires": wires, "trees": trees, "row_spacing_m": spacing, "sun": sun,
           "camera_offset_m": -float(y_row_u) * s,
           "columns": [{k: v for k, v in p.items() if k != "radius_m"} for p in profiles]}
    log.info("%s: next row %.2f m away; sun %s", row, out["row_spacing_m"], out["sun"])
    log.info("%s: %d posts, %d trunks, %d trees with stats, wires at %s", row, len(posts), len(trunks), len(trees),
             [round(w["z_m"], 2) for w in out["wires"]])
    if trees:
        sp = np.diff([t["x_m"] for t in trees])
        log.info("%s: tree heights %.2f-%.2f m (median %.2f), spacing median %.2f m, branches median %d", row,
                 min(t["height_m"] for t in trees), max(t["height_m"] for t in trees), np.median([t["height_m"] for t in trees]),
                 np.median(sp) if len(sp) else 0, np.median([t["branch_count"] for t in trees]))
    (rd / "fused" / "row.json").write_text(json.dumps(out, indent=1))
    plot_parse(row, Pm, C, out)
    return out


def plot_parse(row, Pm, C, info):
    """Side view of the row band with the trees, posts and wires drawn in."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = np.abs(Pm[:, 1]) < 1.2
    idx = np.flatnonzero(sel)
    idx = np.random.default_rng(0).choice(idx, min(len(idx), 500000), replace=False)
    fig, ax = plt.subplots(1, 1, figsize=(28, 7))
    ax.scatter(Pm[idx, 0], Pm[idx, 2], s=0.05, c=C[idx] / 255.0)
    for t in info["trees"]:
        ax.plot([t["x_m"], t["x_m"]], [0, t["height_m"]], "g-", lw=0.8, alpha=0.7)
        ax.text(t["x_m"], t["height_m"] + 0.05, f"{t['height_m']:.1f}\n{t['branch_count']}b", fontsize=6, ha="center", color="g")
    for p in info["posts"]:
        ax.plot([p["x_m"], p["x_m"]], [0, p["top_m"]], "b-", lw=2, alpha=0.5)
    for w in info["wires"]:
        ax.axhline(w["z_m"], color="k", lw=0.3, alpha=0.5)
    ax.set_aspect("equal"); ax.set_xlabel("x along row [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"{row}: band |y|<1.2 m; green = trunks (height, branch count), blue = posts, lines = wires; scale {info['scale_m_per_unit']:.3f} m/unit ({info['scale_source']})")
    fig.tight_layout(); fig.savefig(config.row_dir(row) / "fused" / "row_parse.png", dpi=90); plt.close(fig)
