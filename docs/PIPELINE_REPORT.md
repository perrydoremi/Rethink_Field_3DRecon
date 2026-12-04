# From orchard video frames to a 3D row reconstruction

This report describes every stage of the pipeline that turns the frames under `data/apple_orchard/<row>/` into a metric point cloud of each row (`outputs/<row>/fused/cloud.ply`) and into one cloud of the block (`outputs/block/cloud_block.ply`), with every setting and the reason for it.

## 1. Input data

| item | value |
|---|---|
| site | one dormant trellis-trained apple block at Cornell, three adjacent rows filmed from the alley with the left camera of a ZED X Mini on an Amiga robot (the right camera, stereo depth and calibration are not used) |
| frames | `row1` 425, `row2` 497, `row3` 496 PNG frames, 1200 x 1920 portrait |
| known geometry | trellis posts 2.45 m above ground and 0.14 m in diameter, measured in the field; wire heights 0.76, 1.68, 2.29 and 2.90 m are nominal values, not measured |
| camera | unknown intrinsics, no GPS or IMU |

## 2. Pipeline overview

```
frames (1200x1920 PNG)
  │  A. prepare: every 2nd frame, resized to 600x960 JPEG            img2sim/sfm.py
  ▼
COLMAP sequential SfM ──► largest model ──► one pass ──► row frame   img2sim/sfm.py
  │        poses + sparse points (SfM units)                      outputs/<row>/sfm/
  ▼
  B. pseudo-stereo pairs: every registered frame + a later frame,
     OpenCV rectification, FoundationStereo disparity                img2sim/stereo.py, scripts/fs_infer.py
  │        outputs/<row>/stereo/pairs/<key>/{left,right,valid}.png, meta.json, disp.npy
  ▼
  C. fuse: depth per pair → points in the row frame → voxel vote →
     ground re-levelling                                            img2sim/fuse.py
  │        outputs/<row>/fused/cloud_units.ply, fused.json
  ▼
  D. parse: unbend the row, row line, posts → metric scale, trunks,
     trees, wires                                                   img2sim/parse_row.py
  │        outputs/<row>/fused/cloud.ply (metres), row.json, row_parse.png
  ▼
  E. block: the rows registered to each other through the next row
     that each cloud holds as background                            img2sim/merge_block.py
           outputs/block/cloud_block.ply, block.json, block_top.png
```

Driver: `python -m img2sim.cli <sfm|stereo|fuse|parse|all|block> --row row1`, run in the FoundationStereo environment; COLMAP and FoundationStereo run as subprocesses.

## 3. Stage A: frames and structure from motion

### Algorithm

1. **Frame preparation.** Every `FRAME_STEP`-th source frame is resized to `WORK_SIZE` with Lanczos filtering and stored as JPEG (quality 95) under `outputs/<row>/frames_half/`.
2. **COLMAP 3.13 sequential SfM** with one shared `SIMPLE_RADIAL` camera (f, cx, cy, k): SIFT extraction, sequential matching without loop detection, incremental mapping. If the mapper splits the sequence, the largest model is kept.
3. **One pass** (`forward_pass`). The camera trajectory is projected on its principal axis, and runs of frames travelling one way are found (`walk_segments`: a run ends at a jump of 10 % of the trajectory extent or where the smoothed direction reverses for 20 frames). The first run whose span reaches 80 % of the longest is kept, without its last 3 frames. This drops frames where the camera stops or turns back, such as the last frames of row 2.
4. **Row frame** (`estimate_row_frame`). A ground plane is fitted by RANSAC to the sparse points that lie below the cameras (reprojection error under the 90th percentile, more than 0.15 scale proxies below the mean camera along the camera "down" axis), with the mean camera down axis as a normal hint. `+z` is the plane normal, `+y` the mean viewing direction projected on the plane (towards the row), `+x = y × z` (along the row), origin the first camera dropped onto the ground. Scale is still COLMAP's.

### Hyperparameters

| parameter | value | reason |
|---|---|---|
| `FRAME_STEP` | 2 | neighbouring frames overlap almost fully; every 2nd frame halves the cost and leaves a camera step of 12 to 15 cm |
| `WORK_SIZE` | 600 x 960 | half resolution keeps enough branch detail for matching and lets FoundationStereo ViT-L fit in 16 GB |
| `CAMERA_MODEL` | `SIMPLE_RADIAL` | with views from one side only, a model with more parameters over-fits the self-calibration and curves the trajectory |
| SIFT `max_image_size` / `max_num_features` | 1000 / 8192 | enough features on bark and grass at half resolution |
| sequential `overlap` | 15, quadratic overlap on, loop detection off | frames 15 steps apart still overlap; loop detection matches look-alike trees to each other and distorts the trajectory |
| mapper `init_min_tri_angle` / `abs_pose_min_num_inliers` | 4° / 15 | a forward-moving camera has small triangulation angles; the defaults (16° / 30) drop frames |
| mapper `ba_refine_principal_point` | 0 | the principal point is kept at the image centre |
| `walk_segments` jump / min run / smoothing | 10 % / 20 frames / 15 frames | finds where the camera stops, turns back or jumps |
| ground RANSAC | threshold 0.01 scale proxy, 600 iterations, normal within 30° of the hint | a sloping orchard floor with grass |

## 4. Stage B: dense depth from pseudo-stereo pairs

### Algorithm

1. **Pair selection** (`select_pairs`). For every registered frame `i`, the partner `j` within the next `max_gap` frames whose baseline best matches `target_ratio` times the frame's median scene depth is chosen, rejecting partners that rotate more than `max_rot_deg` or whose baseline runs mostly along the optical axis.
2. **Rectification** (`rectify_pair`). `cv2.stereoRectify` with `CALIB_ZERO_DISPARITY` and `alpha = 1` on the SfM poses and intrinsics, at the working resolution and without cropping; the frame with the smaller rectified x becomes the left image, for which FoundationStereo predicts disparity. The rectified left camera (`R_wl`, `C_l`, `K`, baseline in SfM units) and a validity mask are stored per pair.
3. **FoundationStereo** (`scripts/fs_infer.py`, NVlabs ViT-L checkpoint `23-51-11/model_best_bp2.pth`). One model load per manifest, fp16 autocast, input padded to a multiple of 32, 32 refinement iterations, pixels whose right-image counterpart falls outside the image set invalid. Depth is `Z = f_rect · B / d` in SfM units.

### Hyperparameters

| parameter | value | reason |
|---|---|---|
| `target_ratio` | 0.09 of the median depth | a baseline of about 0.18 m for trees 2 m away: enough parallax, little change in occlusion |
| `max_gap` | 14 frames | the partner search window |
| `max_rot_deg` / `max_forward_frac` | 12° / 0.5 | reject turning or forward-moving pairs, which rectify badly |
| acceptance | baseline error below half the target ratio | otherwise the frame gets no pair |
| FoundationStereo `scale` / `iters` | 1.0 / 32 | the working resolution; FoundationStereo's default number of iterations |

## 5. Stage C: fusion into one row cloud

### Algorithm (`fuse.fuse`)

1. **Points per pair** (`pair_points`). The validity mask is eroded by a 9 x 9 kernel, pixels with a disparity gradient above 1.5 px are dropped (depth jumps between a branch and the background), and pixels with `d > 0.3` and `0.05 < Z < MAX_DEPTH` are unprojected with the rectified intrinsics, moved into the SfM world (`R_wl`, `C_l`) and into the row frame.
2. **Box.** Points farther than 7 m across the row, below −0.5 m or above 4.5 m are discarded. The metric sizes use a provisional scale `ROUGH_CAMERA_HEIGHT_M / camera_height_units` (1.4 m).
3. **Two-stage voxel vote.** Each pair's points are averaged per voxel first (one vote per pair per voxel), then all pairs' voxels are averaged again and a voxel is kept only if at least `min_views` pairs voted for it.
4. **Ground re-levelling.** RANSAC plane on the dense points near the provisional ground; the rotation taking its normal to `+z` and the offset are folded into the row frame (`frame.json` is rewritten), so the ground is exactly `z = 0` and the cameras follow.

Outputs `cloud_units.ply` (SfM units, RGB) and `fused.json` (counts, bounds, provisional scale).

### Hyperparameters

| parameter | value | reason and effect |
|---|---|---|
| `VOXEL_M` | 0.015 (sized with the provisional scale; 1.4 to 1.5 cm at the final scale) | about the stereo noise |
| `min_views` | 2 | removes the false surfaces that a single pair puts into the sky; it also removes thin branches that only one pair sees |
| validity erosion | 9 x 9 | drops the 4 px next to the border of the valid image region, where the rectified image mixes in empty pixels |
| `MAX_DISP_GRADIENT_PX` | 1.5 | drops pixels on depth jumps; also removes some edges of thin branches |
| `MAX_DEPTH_M`, `MAX_LATERAL_M`, `MAX_HEIGHT_M` | 9, 7, 4.5 m (at the provisional scale) | keeps the next row, about 3.8 m away, which the block merge needs |
| `PIXEL_STRIDE` | 1 | every pixel is used |
| ground RANSAC | 3 cm threshold, 500 iterations, normal within 15° of +z | levels the ground on the dense cloud |

## 6. Stage D: parse (metric scale and the row structure)

### Algorithm (`parse_row.parse`)

1. **Straighten.** Sequential SfM bows a row slightly sideways and in height. The trunk-height ridge in `y` and the ground level in `z` are located in 1.5 m bins along the row, fitted with degree-2 polynomials (robust refit after dropping bins off by more than 2.5 median residuals) and subtracted when the bow exceeds 8 cm. The polynomials are stored in `frame.json`.
2. **Row line.** The nearest ridge of points at trunk height (0.15 to 0.6 m) on the camera's side gives `y_row`.
3. **Posts.** Along-row histogram peaks of band points 0.8 to 2.0 m high are column candidates; each gets a profile (axis tracked in 0.25 m bins, 70th-percentile radius, contiguous top, brightness, saturation, branchiness). A post is tall, of constant radius, and either clearly thicker than a trunk or trunk-thick but grey.
4. **Metric scale** = `POST_HEIGHT_M` (2.45 m) / median contiguous post top. Without posts, the camera height is taken as 1.4 m.
5. **Trunks.** Along-row peaks of the near-ground band points (0.12 to 0.6 m) with grey points and post neighbourhoods removed, at least 0.6 m apart.
6. **Trees.** Every band point within 1.1 m across the row goes to the nearest trunk (Voronoi along the row); per tree the local ground, height, canopy radius, widths, lean, vertical / radial / azimuth occupancy profiles and a shell branch count (`treestats.describe`).
7. **Wires.** Height-histogram peaks of points on the row line away from trunks and posts, matched to the nominal heights.
8. **Metric cloud.** `cloud.ply` with the row line at `y = 0`, the first tree at `x = 0`, the ground at `z = 0`; `row.json` with scale, posts, wires, trees, the distance to the next row, a sun estimate from the post shadows and the camera offset.

### Hyperparameters

| parameter | value | reason |
|---|---|---|
| straighten bins / degree / trigger | 1.5 m / 2 / bow > 8 cm | the three rows bow 0.20 to 0.32 m sideways and 0.10 to 0.18 m in height over 31 to 38 m |
| `BAND_HALF_WIDTH_M` / `TREE_HALF_WIDTH_M` | 0.35 / 1.1 m | trellis band for columns; canopy extent for trees |
| `MIN_TREE_SPACING_M` | 0.6 m | planting spacing is about 0.9 m |
| `POST_MIN_HEIGHT_M`, `POST_MIN_RADIUS_M`, `POST_MAX_SATURATION` | 0.8 × post height (1.96 m), a quarter of the post diameter (3.5 cm), 0.075 | a post seen from one side measures 4.5 to 6 cm in radius; weathered posts are grey (saturation 0.03 to 0.07), bark is brown (0.08 to 0.2) |
| post rule | tall and constant radius (CV < 0.3) and (radius ≥ 5.5 cm or grey) | failure case: a post next to a trunk merges with it in the column histogram and is missed |
| `SHELL_RADIUS_M`, `SHELL_Z_MIN_M` | 0.12 to 0.22 m, 0.25 m | shell on which primary branches are counted |
| wire band | 8 cm from the row line, 0.4 m up to the post height, 2 cm height bins, peaks 25 cm apart | the wire heights were not measured in the field, so the detected heights are not checked |

## 7. Stage E: block merge

### Algorithm (`merge_block.main`)

The rows are filmed from the same side, so each row cloud also holds the next row as background. That background places the rows without GPS.

1. **Far row** (`far_structures`). In row A's cloud, along-row histogram peaks in a band around the measured row spacing give the far row's trunks (points 0.15 to 0.6 m high) and its tall columns (0.8 to 3.2 m high).
2. **Match** (`fit_pair`). Row B's own trunks and posts are mapped into A's frame by `x_A = a · x_B + d`. Every scale ratio `a` and shift `d` of a grid is scored by the number of far trunks matched plus `POST_WEIGHT` times the number of far columns matched; at equal score the ratio nearest 1 wins. A least-squares fit on the matched points then refines `a` and `d` (three rounds, dropping residuals above 0.3 m) when at least 6 matches span more than 10 m.
3. **Placement.** B is placed at `y = spacing_A` behind A. Its height offset is the median height at which A's cloud sees the bases of B's trunks (`far_trunk_base_z`, at least 5 trunks).
4. **Compose.** The rows are chained in field order in the first row's frame. Each row contributes the wood (`z > 0.35 m`) of its own half-alleys and the ground up to 0.3 m short of the far row line.

Outputs `cloud_block.ply` (RGB, metres), `cloud_block_rows.ply` (coloured by row), `block.json` (transforms, match statistics, trees and posts in the block frame) and `block_top.png`.

### Hyperparameters

| parameter | value | reason |
|---|---|---|
| `TRUNK_MATCH_M` / `POST_MATCH_M` | 0.2 / 0.6 m | a quarter of the tree spacing; the tolerance for matching a post to a far column |
| `POST_WEIGHT` | 4 | trunks repeat at the tree spacing and are ambiguous on their own |
| `SCALE_RATIOS` | 0.95 to 1.05 in steps of 0.005 | each row has its own scale from its posts |
| shift grid | −50 to 50 m in steps of 0.02 m | covers any offset between the starts of two rows |
| `SIGNS` | (1,) | all rows are filmed from the same side; −1 would try a row filmed from the other side |

## 8. Code and dependencies

### Modules (under `img2sim/` and `scripts/`)

| module | content |
|---|---|
| `sfm.py` | frame preparation, COLMAP driver with largest-model selection, pass detection, row-frame estimation, model I/O |
| `stereo.py` | pseudo-stereo pair selection by baseline-to-depth ratio, OpenCV rectification with left-camera bookkeeping, FoundationStereo manifest driver |
| `scripts/fs_infer.py` | batch FoundationStereo inference |
| `fuse.py` | depth-to-row-frame unprojection, two-stage voxel voting with a pair-count filter, ground re-levelling folded into the frame |
| `parse_row.py`, `treestats.py` | row straightening, row line, post detection and metric scale from the trellis, trunks, Voronoi trees and descriptors, wires, sun estimate |
| `merge_block.py` | registration of the row clouds into one block cloud through the far-row trunks and posts |
| `geometry.py` | RANSAC plane, voxel downsampling, PLY I/O |

### External software

| software | version | role |
|---|---|---|
| COLMAP | 3.13.0 (conda env `colmap`) | structure from motion |
| NVlabs FoundationStereo, in `third_party/FoundationStereo` | ViT-L checkpoint `23-51-11/model_best_bp2.pth` | dense disparity for every pair; its conda env `foundation_stereo` runs all stages |

## 9. Reproduction

```bash
scripts/run_all.sh                                              # all three rows and the block
```

or step by step:

```bash
python -m img2sim.cli all   --row row1                          # sfm, stereo, fuse, parse
python -m img2sim.cli block --row row1 --row row2 --row row3    # after every row, in field order
```
