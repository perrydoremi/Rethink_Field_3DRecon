<div align="center">

## Rethinking Field 3D Reconstruction in the Era of Agentic AI

![Paper](https://img.shields.io/badge/Paper-WACV_2027_Workshops-c94c4c)
[![Code](https://img.shields.io/badge/Code-GitHub-444444)](https://github.com/perrydoremi/Rethink_Field_3DRecon)

</div>

![The orchard rows reconstructed by the stereo-matching baseline (Human A) and by the agent's pipeline, seen from the same moving camera](docs/figures/human_vs_agent.webp)

## 🎯 Overview

This is the agent-synthesized pipeline of the paper. It was written by a coding agent (Claude Code) under a researcher's review, and reconstructs three rows of a dormant apple orchard.

**Input:** the frames of a video filmed along one side of each row, from one uncalibrated camera. No stereo pair, calibration or GPS is used.

**Output:** a colored point cloud of each row in metres, and the rows registered into one block.

```
frames ─► COLMAP SfM ─► pseudo-stereo pairs ─► FoundationStereo ─► two-pair fusion ─► row parsing ─► block merge
          (poses)       (two nearby frames,     (depth)            (row cloud)        (metric scale    (rows registered
                         rectified)                                                    from the posts)  to each other)
```

## 🛠️ Setup

Requirements: Linux, an NVIDIA GPU with 16 GB of memory, and conda.

```bash
git clone https://github.com/perrydoremi/Rethink_Field_3DRecon.git
cd Rethink_Field_3DRecon

# COLMAP 3.13
conda create -n colmap -c conda-forge colmap=3.13.0 -y
export IMG2SIM_COLMAP=$(conda run -n colmap which colmap)

# FoundationStereo; its environment also runs this pipeline
git clone https://github.com/NVlabs/FoundationStereo.git third_party/FoundationStereo
conda env create -f third_party/FoundationStereo/environment.yml
conda activate foundation_stereo
```

Download the FoundationStereo `23-51-11` model folder from the [FoundationStereo model page](https://github.com/NVlabs/FoundationStereo#model-weights) into `third_party/FoundationStereo/pretrained_models/`.

For a FoundationStereo checkout elsewhere, set `IMG2SIM_FOUNDATION_STEREO` to its folder.

## 📊 Data

Download the frames from [Box](https://cornell.box.com/s/fd0fdthy0521xqytl4io1lrpknammn2f). The paper uses the `o-sunny` folder (4.8 GB): open it, click **Download** to get `o-sunny.zip`, and unzip it as `data/apple_orchard`:

```bash
mkdir -p data
unzip o-sunny.zip -d data
mv data/o-sunny data/apple_orchard
```

The rows must end up like this:

```
data
└── apple_orchard
    ├── row1
    │   ├── frame_00001.png
    │   ├── ...
    │   └── ground_truth
    ├── row2
    └── row3
```

Rows 1, 2 and 3 have 425, 497 and 496 frames of 1200 × 1920 pixels, in filming order, from the left camera of a ZED X Mini on an Amiga robot. The pipeline reads only the `frame_*.png` files. Each `ground_truth` folder holds the stitched row picture with the marked trees and posts; the pipeline does not use it. The `o-sim` and `o-snow` folders on Box are not used in this paper.

## 🚀 Run

All three rows and the block, or one row alone:

```bash
scripts/run_all.sh          # row1, row2, row3 and the block
scripts/run_all.sh row1     # one row, no block
```

Or step by step:

```bash
python -m img2sim.cli all --row row1                           # one row: sfm, stereo, fuse, parse
python -m img2sim.cli block --row row1 --row row2 --row row3   # after every row: merge them, in field order
```

A row takes about 15 minutes on one GPU. A single stage runs with `sfm`, `stereo`, `fuse` or `parse` in place of `all`; `--force` recomputes the cached results of `sfm` and `stereo`.

| Stage | What it does |
|---|---|
| `sfm` | COLMAP on every second frame at 600 × 960, with one shared `SIMPLE_RADIAL` camera; sets a row frame with the ground at z = 0 |
| `stereo` | Pairs every frame with a later frame at a baseline of 0.09 × depth, rectifies the pair and runs FoundationStereo |
| `fuse` | Drops depth at mask borders and depth jumps, then keeps the voxels that at least two pairs support |
| `parse` | Straightens the row, finds the trellis posts, sets the metric scale from their height, and finds trunks and wires |
| `block` | Registers neighboring rows by the trunks and posts each row sees in the row behind it |

> **Note:** COLMAP SfM is not deterministic, so a rerun gives slightly different poses, point clouds and counts.

[docs/PIPELINE_REPORT.md](docs/PIPELINE_REPORT.md) gives every setting and the reason for it.

## 📦 Outputs

Everything is written under `outputs/`:

- `<row>/fused/cloud.ply`: the row's point cloud, in metres
- `<row>/fused/row.json`, `row_parse.png`: scale, posts, trunks and wires of the row
- `<row>/sfm/`, `<row>/stereo/`: camera poses, rectified pairs and depth maps
- `block/cloud_block.ply`: the three rows in one frame
- `block/block.json`, `block_top.png`: the transform of each row, and a top view

## 🌳 Another orchard

Put the frames of each row in the layout above, in filming order. Set the height and diameter of your trellis posts in `img2sim/config.py` (`POST_HEIGHT_M`, `POST_DIAMETER_M`). The post height sets the metric scale. Film all rows from the same side.

## 🙏 Acknowledgments

This work builds upon:

- [COLMAP](https://github.com/colmap/colmap)
- [FoundationStereo](https://github.com/NVlabs/FoundationStereo)

## 📝 Citation

```bibtex
@inproceedings{du2027rethinking,
  title     = {Rethinking Field 3D Reconstruction in the Era of Agentic AI},
  author    = {Du, Ruiming and Lin, Yiyuan and Qiu, Tian and Zoubi, Alan and Jiang, Yu},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year      = {2027}
}
```
