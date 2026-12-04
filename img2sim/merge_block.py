"""Merge the separately reconstructed rows into one block cloud.

Each row cloud is in its own row frame (x along the row, y across, z up, metres,
row line at y = 0, first tree at x = 0). The rows are filmed from the same side,
so each cloud also holds the next row as background, at the measured row
spacing. That background places the rows without GPS:

1. In row A's cloud, the trunks and tall columns (posts) of the far row are
   located along x.
2. Row B's own trunks and posts are mapped into A's frame by
   ``x_A = a * x_B + d``, with ``a`` a scale ratio near 1 and ``d`` the shift
   along the row. The ``(a, d)`` that matches most far trunks and posts wins; a
   post counts ``POST_WEIGHT`` times, because trunks repeat at the tree spacing.
3. B is placed at ``y = spacing_A`` behind A, and a z offset removes the ground
   step between the two.

The rows are chained in field order and composed in the first row's frame. Each
row contributes the points of its own half-alleys, so no tree comes from two clouds.

    python -m img2sim.cli block --row row1 --row row2 --row row3

Outputs under ``outputs/block/``: ``cloud_block.ply`` (RGB, metres, first row's
frame), ``cloud_block_rows.ply`` (coloured by row), ``block.json`` (transforms,
match statistics) and ``block_top.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from img2sim import config
from img2sim.geometry import read_ply_xyzrgb, write_ply
from img2sim.parse_row import _hist_peaks

log = logging.getLogger("merge_block")

# All distances are in metres.
TRUNK_MATCH_M = 0.2    # a quarter of the tree spacing
POST_MATCH_M = 0.6
POST_WEIGHT = 4.0
SIGNS = (1,)           # row orientations tried: 1 = filmed from the same side as the row before, -1 = from the other side (turned by 180 deg about z)
SCALE_RATIOS = np.arange(0.95, 1.0501, 0.005)   # scale ratios tried between two rows


def far_structures(P, spacing):
    """Along-row positions of the far row's trunks and tall columns in this row's frame."""
    x, y, z = P.T
    far = (np.abs(y - spacing) < 0.5) & (z > 0.15) & (z < 0.6)
    trunks = np.array([])
    if far.sum() > 200:
        trunks, _ = _hist_peaks(x[far], bins=np.arange(x[far].min() - 0.1, x[far].max() + 0.1, 0.05), smooth=1.5,
                                min_prom_frac=0.12, min_sep_bins=12)
    col = (np.abs(y - spacing) < 0.6) & (z > 0.8) & (z < 3.2)
    columns = np.array([])
    if col.sum() > 200:
        columns, _ = _hist_peaks(x[col], bins=np.arange(x[col].min() - 0.1, x[col].max() + 0.1, 0.05), smooth=1.0,
                                 min_prom_frac=0.3, min_sep_bins=20)
    return np.asarray(trunks, float), np.asarray(columns, float)


def _count(xa, xb_mapped, tol):
    """Entries of ``xa`` with a mapped ``xb`` within ``tol``: (count, mask over ``xa``, index of the nearest ``xb``)."""
    if len(xa) == 0 or len(xb_mapped) == 0:
        return 0, np.zeros(0, bool), np.zeros(0, int)
    dd = np.abs(xa[:, None] - xb_mapped[None, :])
    j = dd.argmin(1)
    ok = dd.min(1) < tol
    return int(ok.sum()), ok, j


def fit_pair(far_trunks, far_columns, own_trunks, own_posts):
    """Best (sign, scale, shift) mapping row B's own x into row A's frame, with match statistics."""
    best = None
    for s in SIGNS:
        for a in sorted(SCALE_RATIOS, key=lambda v: abs(v - 1.0)):   # at equal score the ratio nearest 1 wins
            for d in np.arange(-50, 50, 0.02):
                nt, _, _ = _count(far_trunks, s * a * own_trunks + d, TRUNK_MATCH_M)
                npst, _, _ = _count(far_columns, s * a * own_posts + d, POST_MATCH_M)
                score = nt + POST_WEIGHT * npst
                if best is None or score > best[0]:
                    best = (score, s, a, d, nt, npst)
    score, s, a, d, nt, npst = best
    # similarity refinement on the matched trunks and posts: x_A = s a x_B + d
    xa, xb = [], []
    for A, B, tol in ((far_trunks, own_trunks, TRUNK_MATCH_M), (far_columns, own_posts, POST_MATCH_M)):
        n, ok, j = _count(A, s * a * B + d, tol)
        for i in np.flatnonzero(ok):
            xa.append(A[i]); xb.append(s * B[j[i]])
    xa, xb = np.array(xa), np.array(xb)
    a = float(a)
    if len(xa) >= 6 and np.ptp(xb) > 10:
        for _ in range(3):
            A_ = np.stack([xb, np.ones_like(xb)], 1)
            (a, d), *_ = np.linalg.lstsq(A_, xa, rcond=None)
            res = xa - (a * xb + d)
            keep = np.abs(res) < 0.3
            if keep.sum() < 6:
                break
            xa, xb = xa[keep], xb[keep]
        res = xa - (a * xb + d)
    else:
        d = float(np.mean(xa - a * xb)) if len(xa) else d
        res = xa - (a * xb + d) if len(xa) else np.zeros(0)
    return {"sign": int(s), "scale_ratio": float(a), "shift_m": float(d), "n_far_trunks": int(len(far_trunks)),
            "n_own_trunks": int(len(own_trunks)), "trunks_matched": int(nt), "posts_matched": int(npst), "n_posts": int(len(own_posts)),
            "fit_points": int(len(xa)), "fit_rms_m": float(np.sqrt(np.mean(res ** 2))) if len(res) else None}


def transform_points(P, T):
    """Apply {sign, scale, dx, dy, dz}: rotation by 0 or 180 deg about z, uniform scale, translation."""
    s, a = T["sign"], T["scale"]
    Q = P.copy() * a
    Q[:, 0] = s * Q[:, 0] + T["dx"]
    Q[:, 1] = s * Q[:, 1] + T["dy"]
    Q[:, 2] = Q[:, 2] + T["dz"]
    return Q


def far_trunk_base_z(P, far_trunks, spacing):
    """Height of the far row's trunk bases in this cloud: the same wood that sits at z = 0 in that row's own frame."""
    x, y, z = P.T
    bases = []
    for xc in far_trunks:
        m = (np.abs(x - xc) < 0.12) & (np.abs(y - spacing) < 0.4) & (z > -0.4) & (z < 1.0)
        if m.sum() > 30:
            bases.append(np.percentile(z[m], 3))
    if len(bases) < 5:
        return 0.0, len(bases)
    return float(np.median(bases)), len(bases)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", default=["row1", "row2", "row3"], help="rows in physical order, nearest to the camera side first")
    ap.add_argument("--out", default=str(config.OUTPUTS_ROOT / "block"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for r in args.rows:
        P, C = read_ply_xyzrgb(config.row_dir(r) / "fused" / "cloud.ply")
        info = json.loads((config.row_dir(r) / "fused" / "row.json").read_text())
        far_t, far_c = far_structures(P, info["row_spacing_m"])
        rows[r] = dict(P=P, C=C, info=info, spacing=float(info["row_spacing_m"]),
                       own=np.array(sorted(t["x_m"] for t in info["trees"])), posts=np.array([p["x_m"] for p in info["posts"]]),
                       far_trunks=far_t, far_columns=far_c)
        log.info("%s: %d points, spacing %.2f m, %d trees, %d posts; far row: %d trunks, %d tall columns", r, len(P),
                 rows[r]["spacing"], len(rows[r]["own"]), len(rows[r]["posts"]), len(far_t), len(far_c))
    # chain the transforms: first row is the block frame
    T = {args.rows[0]: {"sign": 1, "scale": 1.0, "dx": 0.0, "dy": 0.0, "dz": 0.0}}
    pairs = []
    for A, B in zip(args.rows[:-1], args.rows[1:]):
        f = fit_pair(rows[A]["far_trunks"], rows[A]["far_columns"], rows[B]["own"], rows[B]["posts"])
        TA = T[A]
        # B in A's frame: x_A = s a x_B + d, y_A = s a y_B + spacing_A ; then A's frame into the block
        s, a, d = f["sign"], f["scale_ratio"], f["shift_m"]
        sB = TA["sign"] * s
        aB = TA["scale"] * a
        dxB = TA["sign"] * TA["scale"] * d + TA["dx"]
        dyB = TA["sign"] * TA["scale"] * rows[A]["spacing"] + TA["dy"]
        TB = {"sign": int(sB), "scale": float(aB), "dx": float(dxB), "dy": float(dyB), "dz": 0.0}
        # vertical placement: B's trunk bases are at z = 0 in B's frame and are seen in A's cloud at the far row
        base_z, n_base = far_trunk_base_z(rows[A]["P"], rows[A]["far_trunks"], rows[A]["spacing"])
        step = TA["scale"] * base_z
        TB["dz"] = float(TA["dz"] + step)
        T[B] = TB
        f.update({"A": A, "B": B, "ground_step_m": float(step), "far_trunk_bases_used": int(n_base)})
        pairs.append(f)
        log.info("%s behind %s: sign %+d, scale ratio %.4f, shift %+.2f m, %d/%d far trunks and %d/%d posts matched, fit rms %s, ground step %+.3f m (%d far trunk bases)",
                 B, A, f["sign"], f["scale_ratio"], f["shift_m"], f["trunks_matched"], f["n_far_trunks"], f["posts_matched"], f["n_posts"],
                 f"{f['fit_rms_m'] * 100:.1f} cm" if f["fit_rms_m"] else "-", step, n_base)
    # compose: each row keeps its own half-alleys
    parts, cols, rowcols = [], [], []
    palette = np.array([[200, 60, 60], [60, 160, 60], [60, 90, 220], [200, 160, 40]])
    for k, r in enumerate(args.rows):
        P, C = rows[r]["P"], rows[r]["C"]
        near = rows[args.rows[k - 1]]["spacing"] if k > 0 else rows[r]["spacing"]
        far = rows[r]["spacing"]
        wood = P[:, 2] > 0.35
        # wood: own half-alleys; ground: up to 0.3 m short of the far row line, because the ground just in
        # front of a row's own camera is below the image and only the nearer row's cloud has it
        keep = np.where(wood, (P[:, 1] >= -0.5 * near) & (P[:, 1] <= 0.5 * far), (P[:, 1] >= -0.5 * near) & (P[:, 1] <= far - 0.3))
        Q = transform_points(P[keep], T[r])
        parts.append(Q); cols.append(C[keep]); rowcols.append(np.tile(palette[k % 4], (keep.sum(), 1)))
        log.info("%s: kept %d of %d points (own half-alleys)", r, keep.sum(), len(P))
    B = np.concatenate(parts); CB = np.concatenate(cols); RB = np.concatenate(rowcols)
    write_ply(out / "cloud_block.ply", B, CB)
    write_ply(out / "cloud_block_rows.ply", B, RB)
    # trees and posts of every row in the block frame
    trees, posts = [], []
    for r in args.rows:
        for t in rows[r]["info"]["trees"]:
            q = transform_points(np.array([[t["x_m"], t.get("y_m", 0.0), 0.0]]), T[r])[0]
            trees.append({"row": r, "x_m": float(q[0]), "y_m": float(q[1]), "height_m": t["height_m"]})
        for p in rows[r]["info"]["posts"]:
            q = transform_points(np.array([[p["x_m"], p["y_m"], 0.0]]), T[r])[0]
            posts.append({"row": r, "x_m": float(q[0]), "y_m": float(q[1]), "top_m": p["top_m"]})
    meta = {"frame": f"{args.rows[0]} row frame (x along the row, y across, z up, metres)", "rows": args.rows, "transforms": T,
            "pairs": pairs, "n_points": int(len(B)), "trees": trees, "posts": posts,
            "bounds_m": {"min": B.min(0).tolist(), "max": B.max(0).tolist()}}
    (out / "block.json").write_text(json.dumps(meta, indent=1))
    # top view of the block and one side view per row
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    idx = rng.choice(len(B), min(len(B), 1500000), replace=False)
    n = len(args.rows)
    fig, ax = plt.subplots(1 + n, 1, figsize=(26, 9 + 3.2 * n), gridspec_kw={"height_ratios": [2.2] + [1] * n})
    ax[0].scatter(B[idx, 0], B[idx, 1], s=0.05, c=CB[idx] / 255.0)
    for t in trees:
        ax[0].plot(t["x_m"], t["y_m"], "g.", ms=4)
    for p in posts:
        ax[0].plot(p["x_m"], p["y_m"], "bs", ms=6, mfc="none")
    for r in args.rows:
        ax[0].text(B[:, 0].min() + 0.3, T[r]["dy"] + 0.4, r, color="k", fontsize=11, weight="bold")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m] (along the rows)"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("block: top view, green = trunks, blue = posts (each row keeps its own half-alleys)")
    for k, r in enumerate(args.rows):
        band = np.abs(B[idx, 1] - T[r]["dy"]) < 1.0
        ax[k + 1].scatter(B[idx][band, 0], B[idx][band, 2], s=0.05, c=CB[idx][band] / 255.0)
        ax[k + 1].set_aspect("equal"); ax[k + 1].set_ylabel("z [m]"); ax[k + 1].set_xlim(B[:, 0].min(), B[:, 0].max())
        ax[k + 1].set_title(f"{r}: side view in the block frame (dz {T[r]['dz']:+.2f} m, scale x{T[r]['scale']:.4f}, shift {T[r]['dx']:+.2f} m)")
    ax[-1].set_xlabel("x [m]")
    fig.tight_layout(); fig.savefig(out / "block_top.png", dpi=90); plt.close(fig)
    log.info("block: %d points -> %s", len(B), out / "cloud_block.ply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
