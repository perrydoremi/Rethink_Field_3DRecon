"""Command line: ``python -m img2sim.cli <stage> --row row1``.

Stages, in order (each reads the previous one's outputs under ``outputs/<row>/``):

  sfm      frames_half/ + sfm/        COLMAP poses, row frame
  stereo   stereo/                    a pseudo-stereo pair and a FoundationStereo disparity for every registered frame
  fuse     fused/cloud_units.ply      fused cloud, ground refinement
  parse    fused/row.json, cloud.ply  posts, metric scale, trunks, trees, wires
  all      the four stages above
  block    outputs/block/             the row clouds registered into one block cloud (after ``parse`` on each row)

The stages need numpy, opencv, scipy, matplotlib and pillow, all of which the FoundationStereo environment
holds. COLMAP and FoundationStereo are spawned by the stages that need them (paths in ``config.py``).
"""

from __future__ import annotations

import argparse
import logging
import sys

STAGES = ("sfm", "stereo", "fuse", "parse")


def run_stage(stage: str, row: str, args) -> None:
    """Run one stage on one row."""
    if stage == "sfm":
        from . import sfm
        sfm.run(row, force=args.force)
    elif stage == "stereo":
        from . import stereo
        stereo.run(row, force=args.force)
    elif stage == "fuse":
        from . import fuse
        fuse.fuse(row)
        fuse.side_views(row)
    elif stage == "parse":
        from . import parse_row
        parse_row.parse(row)
    else:
        raise ValueError(stage)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="img2sim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ("all", "block"))
    ap.add_argument("--row", action="append", help="row1, row2, row3 (repeatable; default all three; for block: in physical order)")
    ap.add_argument("--force", action="store_true", help="recompute cached outputs of the stage")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rows = args.row or ["row1", "row2", "row3"]
    if args.stage == "block":
        from . import merge_block
        return merge_block.main(["--rows", *rows])
    stages = STAGES if args.stage == "all" else (args.stage,)
    for row in rows:
        for stage in stages:
            run_stage(stage, row, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
