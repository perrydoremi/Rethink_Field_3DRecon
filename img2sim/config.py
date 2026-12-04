"""Paths and defaults for the img2sim pipeline.

Everything lives under the project root (the parent of this package). By default COLMAP is the
``colmap`` on the PATH, FoundationStereo is the checkout in ``third_party/FoundationStereo`` and it
runs with the Python that runs the pipeline. Environment variables override each of them
(``IMG2SIM_COLMAP``, ``IMG2SIM_FOUNDATION_STEREO``, ``IMG2SIM_FS_PYTHON``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "apple_orchard"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

FOUNDATION_STEREO_ROOT = Path(os.environ.get("IMG2SIM_FOUNDATION_STEREO", PROJECT_ROOT / "third_party" / "FoundationStereo"))
FOUNDATION_STEREO_PYTHON = Path(os.environ.get("IMG2SIM_FS_PYTHON", sys.executable))
FOUNDATION_STEREO_CKPT = FOUNDATION_STEREO_ROOT / "pretrained_models" / "23-51-11" / "model_best_bp2.pth"

COLMAP_BIN = Path(os.environ.get("IMG2SIM_COLMAP", "colmap"))

# The sources are 1200 x 1920 (portrait). SfM and stereo run on every second frame at half resolution,
# which keeps enough branch detail and fits FoundationStereo (ViT-L) in 16 GB.
FRAME_STEP = 2
WORK_SIZE = (600, 960)  # (width, height)

# COLMAP camera model, self-calibrated in SfM. With views from one side only, a model with more
# parameters than these four over-fits the calibration and curves the trajectory.
CAMERA_MODEL = "SIMPLE_RADIAL"

# Trellis posts of the Cornell block, measured in the field. The post height above ground sets the
# metric scale. Set both from your own measurements for another block.
POST_HEIGHT_M = 2.45
POST_DIAMETER_M = 0.14
# Nominal wire heights, not measured in this block. Used only to label the detected wires.
WIRE_HEIGHTS_M = (0.76, 1.68, 2.29, 2.90)


def row_dir(row: str) -> Path:
    """``outputs/<row>``, created on first use."""
    d = OUTPUTS_ROOT / row
    d.mkdir(parents=True, exist_ok=True)
    return d
