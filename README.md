<div align="center">

<h1>Deep Prior Learning for Embodied Perception</h1>
<h2>VPGGT</h2>

<p>
  <strong>
    Prior-aware 3D perception from images, camera observations and depth.
  </strong>
</p>

<p>
  <a href="https://arxiv.org/abs/2610.05531v1">
    <img src="https://img.shields.io/badge/arXiv-2610.05531v1-b31b1b"
         alt="arXiv paper">
  </a>
  <a href="https://yimouwu.com/vpggt/">
    <img src="https://img.shields.io/badge/Project-Website-green"
         alt="Project website">
  </a>
  <a href="#quick-start">
    <img src="https://img.shields.io/badge/Quick_Start-Inference-blue"
         alt="Quick start">
  </a>
  <a href="#checkpoints">
    <img src="https://img.shields.io/badge/Models-Checkpoints-orange"
         alt="Checkpoints">
  </a>
</p>

<p>
  <a href="https://yimouwu.com/">Yimou Wu</a>,
  <a href="https://wrld.github.io/">Jiaxin Guo</a>,
  <a href="https://www4.mae.cuhk.edu.hk/peoples/liu-yun-hui/">Yun-hui Liu</a><sup>†</sup>,
  <a href="https://www.surgery.cuhk.edu.hk/profile.asp?alias=lizheng">Zheng Li</a><sup>†</sup>
</p>

<p>The Chinese University of Hong Kong</p>
<p><sup>†</sup> Corresponding authors</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#multi-modal-inference">Multi-Modal Inference</a> ·
  <a href="#outputs-and-python-access">Outputs</a> ·
  <a href="#visualization-and-replay">Visualization</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

</div>

## Overview

**VPGGT — Vision-Prior Geometry Grounded Transformer — combines RGB images
with optional camera and depth observations to predict dense geometry and
camera parameters.**

It extends OmniVGGT/VGGT with explicit camera-prior access during refinement
and a prior-conditioned metric-scale branch.

The method has three main components:

- **Sensor-motivated pose corruption:** training and controlled evaluation
  with synthetic noisy camera-pose priors.
- **Prior Residual Connection (PRC):** a parameter-free mechanism that makes
  supplied camera priors directly accessible during camera refinement.
- **Metric Global Attention:** a global scale token conditioned on available
  metric normalization statistics, predicting a shared scale for geometric
  outputs.

### What can I do with this repository?

| You have | You can run |
|---|---|
| RGB images | Image-only geometry inference |
| RGB and camera observations | Camera-conditioned reconstruction |
| RGB and depth observations | Depth-conditioned reconstruction |
| RGB, cameras and depth | Jointly conditioned reconstruction |
| Clean or noisy camera priors and diagnostic GT | Prior / prediction / GT comparisons |
| A saved prediction archive | Export, measurement and visualization without another model forward pass |

The current inference interface groups **camera intrinsics and pose together**
as a camera observation. Depth observations can be supplied independently.

### Why try it?

- Use ordinary image folders; no training-dataset conversion is required.
- Supply observations on all views or selected views only.
- Save dense depth, camera intrinsics, camera poses and available pointmaps.
- Keep native model outputs separate from diagnostic alignment and display filtering.
- Export useful results on a headless server without opening a browser.
- Replay saved predictions locally without loading model weights.

<!-- FIGURE SLOT 1
Replace the table below with:
![VPGGT overview](assets/teaser.png)

Suggested content:
RGB + optional clean/noisy camera observations + optional depth
    -> VPGGT
    -> metric depth, camera trajectory and colored reconstruction.

Label which observations are supplied and which outputs are predicted.
Do not use GT-fitted geometry as an unlabeled native metric result.
-->

<table>
<tr><td align="center">
<br><br>
<strong>Figure 1 — VPGGT at a glance</strong><br>
Images + optional geometric observations → depth, cameras and 3D geometry
<br><br>
<em>Visual overview will be added here.</em>
<br><br>
</td></tr>
</table>

If VPGGT is useful for your work, consider giving the repository a star ⭐
and citing the paper.

## Contents

- [Quick Start](#quick-start)
- [Checkpoints](#checkpoints)
- [Multi-Modal Inference](#multi-modal-inference)
- [Input Formats](#input-formats)
- [Frame Selection and Prior Coverage](#frame-selection-and-prior-coverage)
- [Explicit Masks](#explicit-masks)
- [Ground-Truth Comparisons](#ground-truth-comparisons)
- [Outputs and Python Access](#outputs-and-python-access)
- [Metric Scale and Trajectory Alignment](#metric-scale-and-trajectory-alignment)
- [Visualization and Replay](#visualization-and-replay)
- [Measurements](#measurements)
- [PLY and GLB Export](#ply-and-glb-export)
- [Preparing a Small Example](#preparing-a-small-example)
- [Noisy Camera Priors](#noisy-camera-priors)
- [Method](#method)
- [Training](#training)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)
- [Reproducibility and Limitations](#reproducibility-and-limitations)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Quick Start

### 1. Install

Run from the repository root.

```bash
conda create -n vpggt python=3.10 -y
conda activate vpggt

python -m pip install \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
mkdir -p checkpoints
```

The command above follows the project's experiment environment.
Use a PyTorch build compatible with your machine, and record any environment
changes when reproducing experiments.

Check the installation:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python inference.py --help
```

**New model inference currently requires CUDA.**
Saved-result replay does not execute a model and does not require CUDA.

### 2. Select a checkpoint

Use a scale-enabled VPGGT checkpoint for the metric examples below.

```bash
CKPT="checkpoints/VPGGT.safetensors"
test -f "$CKPT"
```

See [Checkpoints](#checkpoints) for checkpoint types and release status.
`inference.py` loads a local checkpoint; it does not automatically download one.

### 3. Reconstruct your images

Place your images in a directory:

```text
my_scene/
└── images/
    ├── 000000.png
    ├── 000001.png
    └── ...
```

Run:

```bash
python -u inference.py \
  --image_folder my_scene/images \
  --checkpoint "$CKPT" \
  --max_frames 10 \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/my_scene
```

This saves numerical predictions, depth visualizations and camera information.
**No browser or visualization server is required.**

The current loader expects the selected source images to have the same
original resolution. It resizes the full image rather than applying a crop.

Each new inference run requires an empty or nonexistent output directory.
Omit `--out_dir` to create a timestamped directory under `outputs/inference/`.

### 4. Inspect the results

The run contains:

```text
outputs/demo/my_scene/
├── inputs.npz
├── predictions_raw.npz
├── predictions_metric.npz
├── run.json
└── assets/
    └── predictions_metric/
        └── export_<timestamp>/
            ├── rgb/
            ├── depth_pred_native/
            ├── depth_float/
            ├── valid_mask/
            ├── cameras.npz
            ├── cameras.json
            ├── trajectory_pred_native.png
            └── ...
```

Start with:

- `depth_pred_native/`: unaligned predicted-depth visualizations;
- `depth_float/`: numerical predicted-depth arrays;
- `cameras.json`: readable camera matrices;
- `cameras.npz`: camera arrays for downstream code;
- `predictions_metric.npz`: the complete saved metric prediction.

### 5. Optionally open the viewer

```bash
python inference.py \
  --saved_run outputs/demo/my_scene \
  --pred_space metric \
  --gt_compare none \
  --no_export \
  --max_points 500000 \
  --serve \
  --port 8080
```

Open:

```text
http://127.0.0.1:8080
```

The point cap is a display setting. It does not reduce the numerical prediction
arrays saved by inference.

For a remote server, see [Visualization and Replay](#visualization-and-replay).

## Checkpoints

**Public checkpoint download links will be added with the model release.**
Until then, use a local checkpoint with `--checkpoint`.

<!-- RELEASE TODO
Before announcing downloadable models, replace the status above with:
- actual checkpoint download/model-card URLs;
- checkpoint filename and SHA256;
- architecture and PRC setting;
- whether the scale branch is present;
- checkpoint/weight license;
- tested inference command and environment.

Do not point a download badge at a nonexistent Hugging Face repository.
-->

| Checkpoint type | Main use | PRC setting | Saved output space |
|---|---|---|---|
| VPGGT Stage 2, scale-enabled | Prior-conditioned metric geometry | `--prc on` | Raw and metric |
| C2 Stage 1 | Trained PRC geometry baseline | `--prc on` | Raw |
| C1 Stage 1 | Matched training baseline without PRC | `--prc off` | Raw |
| Official OmniVGGT | External implementation through the demo adapter | Not a VPGGT PRC setting | Raw in this adapter |

For a scale-enabled checkpoint:

```bash
--scale auto --pred_space metric
```

For a checkpoint without the scale branch:

```bash
--scale auto --pred_space raw
```

`--scale` controls model construction and must agree with checkpoint keys.
`--pred_space` chooses which already-saved output space to export or view.

Do not disable the scale branch merely to visualize relative geometry:

```bash
# Correct for viewing raw output from a scale-enabled checkpoint:
--pred_space raw
```

The loader uses strict checkpoint loading, except for the explicitly handled
tracking-head keys in the VPGGT path.

### Official OmniVGGT adapter

The unified entry point can also use an existing official OmniVGGT checkout:

```bash
python inference.py \
  --model omnivggt \
  --omni_root /path/to/OmniVGGT-official \
  --checkpoint /path/to/OmniVGGT.safetensors \
  --image_folder my_scene/images \
  --max_frames 10 \
  --gt_compare none \
  --pred_space raw \
  --out_dir outputs/demo/omnivggt_my_scene
```

Do not pass VPGGT-only options such as `--prc`, `--scale` or
`--num_iterations` to this mode.

This is a demo adapter, not a claim of identical preprocessing to every
external benchmark.

## Multi-Modal Inference

The following examples use a local scale-enabled checkpoint:

```bash
CKPT="checkpoints/VPGGT.safetensors"
```

### Images and cameras

```bash
python inference.py \
  --image_folder my_scene/images \
  --camera_folder my_scene/cameras \
  --checkpoint "$CKPT" \
  --pose_is_metric \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/my_scene_camera
```

Camera files may contain clean poses, noisy poses, or estimates from an
upstream system.

**Providing a camera folder does not declare those cameras to be GT.**

### Images and depth

```bash
python inference.py \
  --image_folder my_scene/images \
  --depth_folder my_scene/depths \
  --checkpoint "$CKPT" \
  --depth_is_metric \
  --z_far 10 \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/my_scene_depth
```

This example assumes metre-valued NPY Z-depth.
Choose `--z_far` according to the declared validity policy for your data.

For PNG depth, also supply its decoding divisor:

```bash
--depth_png_scale 1000
```

Use that value only when the actual encoding is 1000 stored units per
decoded depth unit. The loader does not infer depth units.

### Images, cameras and depth

```bash
python inference.py \
  --image_folder my_scene/images \
  --camera_folder my_scene/cameras \
  --depth_folder my_scene/depths \
  --checkpoint "$CKPT" \
  --pose_is_metric \
  --depth_is_metric \
  --z_far 10 \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/my_scene_camera_depth
```

By default, a supplied observation folder enables automatic discovery of
matching files on the selected RGB views.

To require observations on every selected view:

```bash
--camera_ratio 100 --depth_ratio 100
```

To use exact selected-window indices:

```bash
--camera_indices 0 2 4 \
--depth_indices 1 3
```

If any camera observations are supplied, selected view `0` must have one.

### Processed C3VD example

This example uses a scene from the project's C3VD test split and assumes
preprocessing has converted pose translations and depth to metres.

```bash
SCENE="datasets/splits/c3vd_test/cecum_t4_a"

python inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset c3vd \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --mask_dir "$SCENE" \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/c3vd_test_camera
```

This supplies cameras but no depth observations.
GT depth is loaded separately after inference for diagnostics.

The supplied cameras in this example are the scene's clean camera files.
This is a clean-prior-conditioned example, not a noisy-prior experiment.

### Processed TartanAir-V2 example

```bash
SCENE="datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000"

python inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset tartanair_v2 \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/tartanair_camera
```

To supply all depth observations as well:

```bash
--depth_ratio 100 --depth_is_metric
```

Use a different output directory for the new run.

## Input Formats

### Folder layout

This layout is intended for inference without training-dataset preprocessing:

```text
my_scene/
├── images/
│   ├── 000000.png
│   ├── 000001.png
│   └── 000002.png
├── cameras/
│   ├── 000000.txt
│   └── 000002.txt
├── depths/
│   └── 000001.npy
└── masks/
    ├── 000000.npy
    ├── 000001.npy
    └── 000002.npy
```

Use:

```bash
--image_folder my_scene/images
--camera_folder my_scene/cameras
--depth_folder my_scene/depths
--mask_dir my_scene/masks
```

Only `--image_folder` is required for this input layout.
No sibling camera, depth or mask directory is implicitly enabled.

Files are associated by frame stem, not by directory enumeration order.

Common image formats are supported, including PNG and JPEG.
Keep unrelated images out of the RGB directory, or set `--rgb_glob`.

### Processed layout

The CUT3R/OmniVGGT-style processed layout remains supported:

```text
scene/
├── 000000_rgb.png
├── 000000_cam.npz
├── 000000_depth.npy
├── 000000_mask.npy
├── 000003_rgb.png
├── 000003_cam.npz
├── 000003_depth.npy
└── 000003_mask.npy
```

Use:

```bash
--scene_dir /path/to/scene
```

In this mode, camera and depth coverage default to zero unless selected
through ratios, indices, or an explicit observation source.

GT discovery is controlled independently by `--gt_compare`.

### Camera NPZ

Default keys:

```text
camera_pose          [3,4] or [4,4]
camera_intrinsics    [3,3]
```

Default convention:

```text
OpenCV camera-to-world
+X right, +Y down, +Z forward
```

Options:

```bash
--pose_convention c2w
--pose_key camera_pose
--intrinsics_key camera_intrinsics
--pose_to_m 1
```

Use `--pose_convention w2c` only for files actually storing world-to-camera
matrices.

`--pose_to_m` multiplies stored translations to convert them to metres.

### Camera TXT

The reader accepts either:

1. three rows of a `3×4` pose followed by three rows of `3×3` intrinsics; or
2. four rows of a `4×4` pose followed by three rows of `3×3` intrinsics.

Example of the six-row format:

```text
1 0 0 0
0 1 0 0
0 0 1 0
1000 0 640
0 1000 360
0 0 1
```

Intrinsics must correspond to the original RGB resolution.
The loader updates them for its processed image grid.

### Depth

Depth must be camera **Z-depth**, not Euclidean range along the viewing ray.

NPY decoding:

```text
depth = loaded_value * depth_to_m
```

PNG decoding:

```text
depth = stored_pixel / depth_png_scale * depth_to_m
```

Depth must be aligned with the full original RGB image.
Invalid values are excluded using finite/positive checks, the configured
far limit and any explicitly enabled file mask.

The generic PNG reader does not decode every dataset-specific format.
Bit-reinterpreted half-float PNG and integer-encoded depth PNG require
different preprocessing.

### Filename templates

Standard names are detected automatically. Templates are optional:

```bash
--camera_template '{stem}_cam.npz'
--depth_template '{stem}_depth.npy'
--mask_template '{stem}_mask.npy'
```

Ambiguous candidates raise an error rather than selecting one silently.

### Shared source conventions

The current CLI uses the same pose convention, camera keys and unit-decoding
settings for supplied observations and separately loaded diagnostic targets.

Normalize sources beforehand if their conventions or units differ.
For a direct prior/GT comparison, they must also describe the same world
coordinate system.

### Inspect without loading a model

```bash
python inference.py \
  --inspect \
  --scene_dir datasets/splits/c3vd_test/cecum_t4_a \
  --dataset c3vd \
  --mask_dir datasets/splits/c3vd_test/cecum_t4_a
```

Inspection reports selected frames, sizes, observation indices, mask files
and depth statistics. It does not establish physical units or validate
train/test membership.

## Frame Selection and Prior Coverage

### Frame selection

Source positions index the naturally sorted RGB list.
They are not necessarily the integer IDs in filenames.

```bash
--start 0 --end 28 --stride 3 --max_frames 10
```

selects source positions:

```text
0, 3, 6, 9, 12, 15, 18, 21, 24, 27
```

`end` is exclusive. The frame cap is applied after striding.

Explicit positions override the range options:

```bash
--frames 0 3 9 15 24 40
```

| Layout | Default stride | Default frame cap |
|---|---:|---:|
| `--image_folder` | 1 | Unlimited |
| `--scene_dir` | 3 | 10 |

`--max_frames 0` removes the frame cap.

All selected views are passed to the model together. More views can increase
GPU memory and runtime substantially; start with a small selection.

### Observation selection

Priority is:

1. explicit `--camera_indices` / `--depth_indices`;
2. explicit percentage ratios;
3. automatic discovery for an explicitly supplied observation folder;
4. otherwise no observations.

| Setting | Meaning |
|---|---|
| `--camera_ratio 0 --depth_ratio 0` | No camera or depth observations |
| `--camera_ratio 100 --depth_ratio 0` | Cameras on every selected view |
| `--camera_ratio 0 --depth_ratio 100` | Depth on every selected view |
| `--camera_ratio 100 --depth_ratio 100` | Cameras and depth on every selected view |

Ratios are percentages in `[0,100]` and select a prefix using:

```python
indices = list(range(round(S * ratio / 100.0)))
```

An empty explicit index list disables that modality:

```bash
--depth_indices
```

Explicitly requested files must exist.
Automatic folder discovery permits partial availability.

If an automatically discovered depth folder yields no matching files,
the script warns and continues with `D=0`.

Metric declaration flags do not create observations:

```bash
--pose_is_metric
--depth_is_metric
```

Check the printed indices or `inputs.npz` to see what was actually supplied.

## Explicit Masks

Enable file masks with one option:

```bash
--mask_dir /path/to/masks
```

Without this option, external mask files are not searched during new inference.

### Contract

- Every selected RGB view must have a corresponding mask.
- `0` means invalid; positive values mean valid.
- Masks must be finite, numeric, two-dimensional arrays.
- Each mask must match the original RGB grid and spatial alignment.
- Missing files or incompatible shapes raise an error.
- Masks follow the RGB resize internally using nearest-neighbor sampling.

There is no separate mask-resize switch.
Matching dimensions alone do not prove that a cropped or rotated mask is aligned.

### What the mask affects

For a new run, the explicit validity mask is used for:

- supplied-depth validity;
- RGB export and preview support;
- predicted-depth visualization support;
- point-cloud display and export;
- diagnostic comparison support;
- measurement endpoint validation.

Full numerical predicted-depth arrays remain available.
The saved validity mask is separate from the predicted values.

### Masking the model's RGB input

By default, `--mask_dir` does not alter the RGB tensor sent to the model.

To zero invalid RGB before inference:

```bash
--mask_dir /path/to/masks --mask_rgb_input
```

This changes model inputs and requires a new inference run.

### Masks during replay

New archives store processed pixel validity.
Replay uses that saved support without needing the original mask directory.

An additional replay mask:

```bash
python inference.py \
  --saved_run outputs/demo/my_scene \
  --mask_dir /path/to/masks \
  --gt_compare none
```

is intersected with the saved support.

It changes downstream output validity only. It cannot retroactively change
the RGB or depth observations used by the original inference.

### Mask provenance

Distinguish between:

- known camera/FOV masks;
- manually specified regions;
- predicted semantic masks;
- masks derived from GT depth.

A GT-derived mask is not a model-predicted sky mask.
Using it to change model inputs introduces additional GT-derived information.

The RGB black/white threshold filters are not part of this entry point.

## Ground-Truth Comparisons

Use:

```bash
--gt_compare auto
--gt_compare none
--gt_compare pose
--gt_compare depth
--gt_compare both
```

| Mode | Behavior |
|---|---|
| `auto` | Load available diagnostic cameras and depth |
| `none` | Do not load diagnostic targets |
| `pose` | Require camera targets for every selected view |
| `depth` | Require depth targets for every selected view |
| `both` | Require both target types for every selected view |

`--no_gt` remains a compatibility alias for `--gt_compare none`.

`auto` permits missing targets; it does not suppress malformed-file or
invalid-unit errors.

### Folder inputs: declare GT separately

```bash
python inference.py \
  --image_folder my_scene/images \
  --camera_folder my_scene/cameras_noisy \
  --gt_camera_folder my_scene/cameras_gt \
  --gt_depth_folder my_scene/depths_gt \
  --checkpoint "$CKPT" \
  --pose_is_metric \
  --depth_ratio 0 \
  --z_far 10 \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/my_scene_compare
```

This supplies noisy cameras to the model while keeping GT cameras and depth
separate for diagnostics.

The input and GT camera folders may be the same when the supplied cameras
really are GT.

For a pose-only comparison:

```bash
--camera_folder my_scene/cameras \
--gt_camera_folder my_scene/cameras \
--gt_compare pose
```

### Processed scenes

For `--scene_dir`, diagnostic sources default to the scene's camera and depth
files. Separate GT folders can override those sources.

### Important distinctions

- `--depth_ratio 0` means no depth observations are supplied to the model.
- `--gt_compare depth` or `both` may still load GT depth after inference.
- `--gt_compare none` does not disable camera/depth observations already selected.
- Diagnostic GT folders are registered when creating the run.
- Replay uses the run's recorded sources and cached `targets.npz`.

GT comparisons are demo diagnostics, not replacements for the fixed evaluator.

## Outputs and Python Access

### Run structure

```text
run/
├── inputs.npz
├── predictions_raw.npz
├── predictions_metric.npz        # scale-enabled checkpoints only
├── targets.npz                   # when diagnostic targets are loaded
├── targets_manifest.json         # provenance for newly cached targets
├── run.json
└── assets/
    └── <prediction-stem>/
        └── export_<timestamp>/
            ├── rgb/
            ├── depth_input/
            ├── depth_gt/
            ├── depth_pred_native/
            ├── depth_pred/
            ├── depth_compare/
            ├── depth_float/
            ├── valid_mask/
            ├── pixel_support.npz
            ├── cameras.npz
            ├── cameras.json
            ├── intrinsics_gt_prior_pred.png
            ├── trajectory_pred_native.png
            ├── trajectory_prior_vs_gt.png
            ├── trajectory_gt_prior_pred_no_scale_fit.png
            ├── trajectory_gt_prior_pred_sim3_DIAGNOSTIC.png
            ├── trajectory_alignment.json
            ├── diagnostic.json
            ├── export_settings.json
            └── pred_view/        # when viewing, measuring or exporting clouds
```

Some outputs depend on available observations, GT, geometry heads and
non-degenerate trajectory support.

Each export invocation creates a new directory so that files from different
settings are not silently mixed.

### Prediction archive

The standardized archive uses the selected-view dimension `S`:

| Key | Shape / meaning |
|---|---|
| `images` | `[S,3,H,W]`, model-input RGB |
| `depth` | `[S,H,W,1]`, camera Z-depth |
| `depth_conf` | Per-pixel depth confidence |
| `extrinsic` | `[S,3,4]`, OpenCV world-to-camera |
| `intrinsic` | `[S,3,3]`, processed-grid intrinsics |
| `world_points` | `[S,H,W,3]`, point-head output when available |
| `world_points_conf` | Point-head confidence when available |
| `frame_stems` | Frame identities |
| `pixel_valid_mask` | `[S,H,W]`, saved explicit pixel support in new archives |
| `original_size_wh` | Original image dimensions in new archives |
| `units` | `m` or `arbitrary` |
| `metric_applied` | Whether metric conversion has already been applied |
| `metric_scaling_factor` | Model scale metadata when available |

The archive's `extrinsic` is W2C.
The exported `cameras.npz` uses explicitly named C2W fields.

### Read results with NumPy

```python
import numpy as np

path = "outputs/demo/my_scene/predictions_metric.npz"

with np.load(path, allow_pickle=False) as data:
    depth = data["depth"]
    K = data["intrinsic"]
    E = data["extrinsic"]
    stems = data["frame_stems"]
    units = str(data["units"].item())

T_w2c = np.tile(np.eye(4, dtype=np.float64), (len(E), 1, 1))
T_w2c[:, :3, :] = E
T_c2w = np.linalg.inv(T_w2c)

print("Depth:", depth.shape, units)
print("Intrinsics:", K.shape)
print("C2W poses:", T_c2w.shape)
print("Frames:", stems.tolist())
```

### Camera exports

`cameras.npz` includes:

```text
pred_c2w_native
pred_K
pred_units
camera_prior_index
supplied_c2w_m
supplied_K                  # when supplied cameras exist
gt_camera_index
gt_c2w_m
gt_K                        # when GT cameras exist
```

Supplied and GT arrays are indexed by their corresponding index arrays.

These are numerical camera outputs, not the fitted trajectory coordinates
used only for diagnostic plots.

### Depth assets

| Directory | Contents |
|---|---|
| `rgb/` | Processed model-input RGB, with explicit display support |
| `depth_input/` | Actually supplied depth views |
| `depth_gt/` | Diagnostic GT depth visualizations |
| `depth_pred_native/` | Unaligned predicted depth on explicit valid support |
| `depth_pred/` | Prediction displayed on GT-valid comparison support |
| `depth_compare/` | RGB / GT / prediction panels |
| `depth_float/` | Full numerical native predicted-depth arrays |
| `valid_mask/` | Finite-positive predicted support intersected with explicit masks |

For metric predictions, native and GT-comparison depth PNGs use a common
GT-derived color range when available, but may use different support.

For raw predictions, comparison panels use labeled per-frame median alignment.
`depth_pred_native/` remains unaligned.

Black pixels in a comparison PNG indicate the selected display support.
They are not evidence of a predicted sky-segmentation head.

## Metric Scale and Trajectory Alignment

### Three different operations

| Operation | Purpose |
|---|---|
| Raw → metric | Apply the model's predicted scale |
| Coordinate-frame alignment | Place trajectories in comparable coordinates |
| Metres → centimetres/millimetres | Change the displayed unit |

These operations must not be conflated.

### Metric scale is applied once

For model-predicted scale `s`:

```text
metric depth        = s * raw depth
metric translations = s * raw translations
metric pointmaps    = s * raw pointmaps
```

Rotations, intrinsics and confidence values are unchanged by this conversion.

`predictions_metric.npz` is already converted.
Do not multiply its depths, camera translations or measurements by the factor again.

`--pred_space auto` prefers the metric archive when it exists.

### Input metric declarations

| Option | Responsibility |
|---|---|
| `--pose_to_m` | Convert stored pose translations |
| `--depth_to_m` | Convert decoded depth values |
| `--pose_is_metric` | Declare metric pose evidence for conditioning |
| `--depth_is_metric` | Declare metric depth evidence for conditioning |
| `--scale` | Match model construction to the checkpoint |
| `--pred_space` | Select the saved output space |

The metric flags affect model conditioning, not just unit labels.
Do not change them merely to switch between raw and metric visualization.

A metric output declaration is not a guarantee of metric accuracy.

### Reading trajectory plots

| Plot | Interpretation |
|---|---|
| `trajectory_pred_native.png` | Prediction in its native coordinate frame |
| `trajectory_prior_vs_gt.png` | Available prior/GT trajectories under a common reference transform |
| `trajectory_gt_prior_pred_no_scale_fit.png` | Metric prediction aligned by a reference camera pose; no GT scale fit |
| `trajectory_gt_prior_pred_sim3_DIAGNOSTIC.png` | GT-fitted shape comparison with the first corresponding center fixed |

Use the **no-scale-fit** plot when inspecting the model's metric trajectory.

The Sim(3) diagnostic additionally fits rotation and scale to GT.
Its fitted scale is not the model's `metric_scaling_factor`.

The anchored Sim(3) diagnostic constrains the first corresponding camera
center, not the camera orientation. It is skipped without sufficient
non-collinear camera-center support.

GT and supplied priors receive the same coordinate transform.
A noisy prior's initial error is not removed by independently re-centering it.

Plot filenames are stable identifiers; a plot contains only the sources
actually available for that run.

### Scale diagnostics

Useful metadata includes:

```text
run.json:
    metric_scaling_factor
    scale_prior_valid
    scale_token_inputs

diagnostic.json:
    per_frame[*].median_alignment_factor_DIAGNOSTIC
    per_frame[*].median_aligned_absrel_DIAGNOSTIC
    per_frame[*].native_metric_absrel_DIAGNOSTIC

trajectory_alignment.json:
    metric_prediction
    sim3_DIAGNOSTIC
```

Recorded normalization factors can remain nontrivial when a modality is not
valid metric evidence. The model then uses its conditioning placeholder.

Camera coverage is view-based.
Scale-conditioning depth coverage is based on valid supplied pixels.

Do not confuse these input statistics with prediction-dependent scale-loss
targets.

## Visualization and Replay

The default workflow is headless export.
Add `--serve` only when an interactive viewer is wanted.

### Replay a saved run

```bash
RUN="outputs/demo/my_scene"

python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --gt_compare none \
  --no_export \
  --max_points 500000 \
  --serve \
  --port 8080
```

Replay:

- does not load a checkpoint;
- does not run a model forward pass;
- does not apply metric scaling again;
- preserves the saved numerical prediction archives.

`--no_export` skips the standard RGB/depth/camera asset export.
It does not itself disable GT loading; use `--gt_compare none` for that.

### Regenerate diagnostic assets

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --gt_compare both
```

This uses cached targets or the original run's registered GT sources.
No viewer is started.

### Select raw geometry

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space raw \
  --gt_compare none \
  --no_export \
  --serve
```

Raw geometry is in arbitrary model units.
It is not a new prediction from a scale-disabled model.

### GT reconstruction

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --gt_compare both \
  --view_source gt \
  --no_export \
  --max_points 500000 \
  --serve \
  --port 8081
```

This requires complete camera and depth targets for every selected view.

`--view_source` selects geometry for the viewer, measurements and cloud export.
It does not rewrite prediction archives.

### Point-head reconstruction

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --gt_compare none \
  --use_point_map \
  --no_export \
  --max_points 500000 \
  --serve
```

This uses the point head rather than depth unprojection.
It is a different geometry source, not a repair of predicted poses.

### A portable prediction NPZ

```bash
python inference.py \
  --view_npz /path/to/predictions_metric.npz \
  --gt_compare none \
  --no_export \
  --serve
```

The file already selects the output space, so omit `--pred_space`.

A lone prediction archive does not provide GT comparisons.
New archives include processed masks and original image-size metadata.

### Viewer controls

| Control | Action |
|---|---|
| Drop lowest confidence (%) | Filter by confidence percentile |
| Point frames | Show all frames or one selected frame |
| Point budget | Enable/disable the configured positive point cap |
| Point size / scene radius | Adjust rendered point size |
| Camera size / scene radius | Adjust camera frustums |
| Show cameras | Hide/show camera frustums |
| Go to selected camera | Navigate to the selected camera |
| Reset overview | Restore the overview or saved viewpoint |
| Save screenshot | Save a rendered PNG and viewpoint metadata |
| Distance: processed-image pixels | Add a pixel-pair measurement |

Clicking a frustum also selects its viewpoint.

Confidence is a model output used for ranking points.
It is not necessarily a calibrated probability or semantic mask.

### Remote server viewing

Keep the server bound to localhost and forward the port from your local computer:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L 8080:127.0.0.1:8080 \
  -p SSH_PORT USER@SERVER
```

Keep that terminal open and visit:

```text
http://127.0.0.1:8080
```

The SSH port and viewer port are different settings.

Running replay on a remote server saves inference time, but the point cloud
still travels to the browser. It does not eliminate the network path.

Start with a modest display cap, such as:

```bash
--max_points 100000
```

Then increase it after checking browser and connection stability.

### Replay locally without CUDA

Transfer:

```text
inference.py

run/
├── inputs.npz
├── predictions_metric.npz
├── run.json
└── targets.npz             # only when GT is needed
```

Transfer the raw archive too if raw-space replay is wanted.
Keep target provenance metadata when available.

Example local environment:

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install numpy pillow matplotlib viser
```

Optional GLB export:

```bash
python -m pip install trimesh
```

PyTorch is lazily imported by the model-execution path, not by the standalone
NPZ replay path.

For reproducible viewer behavior, record and match the tested Viser version.

Run locally:

```bash
python inference.py \
  --saved_run /path/to/run \
  --pred_space metric \
  --gt_compare none \
  --no_export \
  --max_points 500000 \
  --serve
```

Local replay removes the remote WebSocket transfer.
It does not remove local RAM, browser or graphics-rendering limits.

## Measurements

Measure the Euclidean distance between two image-associated 3D points:

```text
frameA uA vA frameB uB vB
```

Coordinates refer to the **processed RGB grid**:

- `frame`: selected-window index;
- `u`: horizontal pixel coordinate;
- `v`: vertical pixel coordinate.

Example:

```bash
python inference.py \
  --saved_run outputs/demo/my_scene \
  --pred_space metric \
  --gt_compare none \
  --measure 0 180 210 0 340 210 \
  --distance_unit m \
  --no_export
```

The coordinates above are illustrative. Inspect the processed RGB dimensions
and choose endpoints on valid, reliable surfaces.

Outputs include:

```text
pred_view/
├── measurements.json
└── measurement_images/
    └── 000.png
```

Add `--serve` for interactive 3D annotations.
Repeat `--measure` to add multiple pairs.

### Units

```text
--distance_unit m
--distance_unit cm
--distance_unit mm
```

These only change display units:

```text
0.012 m = 1.2 cm = 12 mm
```

They do not improve measurement accuracy.

Raw predictions remain in arbitrary units.
Requesting millimetres does not supply a missing metric scale.

### Geometry and validity

By default, points are reconstructed from predicted Z-depth, intrinsics and poses.
With `--use_point_map`, measurements use point-head geometry.

Measurements:

- use full numerical geometry, not the displayed point subset;
- reject endpoints outside explicit valid support;
- require valid numerical point/depth and confidence values;
- are straight-line chord distances, not surface geodesics;
- can be unreliable for moving objects measured across different frames;
- are labeled as estimates when derived from predictions.

A pixel-pair measurement is not a uniform image-wide scale bar.

## PLY and GLB Export

```bash
python inference.py \
  --saved_run outputs/demo/my_scene \
  --pred_space metric \
  --gt_compare none \
  --no_export \
  --conf_percentile 0 \
  --max_points 0 \
  --save_ply \
  --save_glb
```

`--max_points 0` means no display/export point cap.
GLB export requires `trimesh`.

Cloud files are written to:

```text
<run>/assets/<prediction-stem>/export_<timestamp>/pred_view/
```

Exports contain point geometry and RGB, not the Python GUI or measurement labels.

The PLY writer does not store confidence or frame IDs.
Filtered exports cannot recover discarded points or reproduce the complete
confidence slider.

GLB point-primitive support depends on the viewer.
Use NPZ replay for the same interactive Viser workflow.

Cloud exports use command-line settings before the viewer starts.
Changing a slider does not automatically rewrite an exported file.

## Preparing a Small Example

A processed scene can be converted into a folder-layout example by copying
and renaming files. Camera NPZ files do not need to be converted to TXT.

<details>
<summary>Export ten C3VD views into a standalone example folder</summary>

```bash
SCENE="datasets/splits/c3vd_test/cecum_t4_a"
EXAMPLE="example/c3vd_cecum_t4_a"

python - "$SCENE" "$EXAMPLE" <<'PY'
import shutil
import sys
from pathlib import Path

from inference import natural_key

scene = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
positions = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]

if output.exists():
    raise SystemExit(f"Choose a new example directory: {output}")

rgb_paths = sorted(scene.glob("*_rgb.png"), key=natural_key)
if not rgb_paths or max(positions) >= len(rgb_paths):
    raise ValueError("Requested positions are outside the scene RGB list")

plan = []
for position in positions:
    rgb = rgb_paths[position]
    stem = rgb.name[:-len("_rgb.png")]

    for folder, source_suffix, destination_suffix in (
        ("images", "_rgb.png", ".png"),
        ("cameras_gt", "_cam.npz", ".npz"),
        ("depths_gt", "_depth.npy", ".npy"),
        ("masks", "_mask.npy", ".npy"),
    ):
        source = scene / f"{stem}{source_suffix}"
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = output / folder / f"{stem}{destination_suffix}"
        plan.append((source, destination))

for source, destination in plan:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

print("Created:", output)
print("Original files were not modified.")
PY
```

Run the example:

```bash
python inference.py \
  --image_folder example/c3vd_cecum_t4_a/images \
  --camera_folder example/c3vd_cecum_t4_a/cameras_gt \
  --gt_camera_folder example/c3vd_cecum_t4_a/cameras_gt \
  --gt_depth_folder example/c3vd_cecum_t4_a/depths_gt \
  --mask_dir example/c3vd_cecum_t4_a/masks \
  --checkpoint "$CKPT" \
  --dataset c3vd \
  --pose_is_metric \
  --depth_ratio 0 \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/c3vd_example
```

The converter copies data without changing its units or camera convention.
It does not generate noisy priors.

</details>

Check dataset redistribution terms before committing images, depths or
other dataset assets to a public repository.

## Noisy Camera Priors

A frozen prior archive is optional, not a prerequisite for inference.

### Per-frame camera files

Use existing noisy camera files directly:

```bash
--camera_folder my_scene/cameras_noisy \
--gt_camera_folder my_scene/cameras_gt
```

The files follow the same camera format as clean observations.
Folder names do not establish the noise model or its evaluation provenance.

### Optional trajectory archive

`--camera_prior_npz` accepts:

```text
stems    [N]
c2w_m    [N,4,4]
```

Contract:

- unique frame stems;
- OpenCV camera-to-world poses;
- translations already in metres.

The archive overrides supplied poses.
Intrinsics are still read from the selected per-frame camera files.

Example:

```bash
python inference.py \
  --scene_dir datasets/splits/c3vd_test/cecum_t4_a \
  --camera_prior_npz /path/to/existing_noisy_prior.npz \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --checkpoint "$CKPT" \
  --dataset c3vd \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/c3vd_noisy
```

Reuse the actual prior data associated with an experiment when making
matched comparisons. Record the seed, profile, severity, frame rate and
trajectory scope if generating a new synthetic corruption.

### Training caches

The current Stage-1 training configuration requests:

```text
noisy_extrinsics_v1.joblib
noisy_extrinsics_v2.joblib
noisy_extrinsics_v3.joblib
noisy_extrinsics_v4.joblib
```

It uses a clean-prior probability of `0.2`.
Otherwise, an available noisy version is selected for the multi-view item.

Inspect the generator before using it:

```bash
python vpggt/scripts/generate_noisy_priors.py --help
```

A generated version `5` is not automatically the formal evaluation corruption.
The inference CLI does not currently read these training joblib caches directly.

The demo's `--seed` controls display subsampling, not pose-noise generation.

## Method

### Prior-aware refinement

Geometric inputs can be useful even when they are imperfect.
VPGGT studies how a VGGT-derived model can use camera observations during
refinement rather than relying only on their earlier feature-level encoding.

PRC provides explicit access to the available camera-prior state.
It adds no trainable parameters by itself.

### Prior-conditioned metric scale

Metric Global Attention conditions a global token on available pose/depth
normalization statistics and predicts a shared metric factor.

The scale conversion is applied consistently to depth, translations and
pointmaps. It does not by itself impose geometric consistency between the
separately predicted heads.

<!-- FIGURE SLOT 2
Replace the table below with:
![Prior-aware refinement and metric scale](assets/method.png)

Suggested panels:
(a) prior dilution / why prior access matters;
(b) PRC in camera refinement;
(c) global scale token and one-time metric conversion.

Use the actual architecture and notation from the paper.
-->

<table>
<tr><td align="center">
<br><br>
<strong>Figure 2 — Prior-aware refinement and metric scale</strong><br>
PRC in the camera head · metric conditioning in global attention
<br><br>
<em>Method figure will be added here.</em>
<br><br>
</td></tr>
</table>

### Qualitative results

<!-- FIGURE SLOT 3
Replace the table below with:
![VPGGT qualitative results](assets/qualitative_results.png)

Suggested panels:
- RGB / predicted metric depth / GT depth;
- GT / supplied prior / prediction trajectory without GT scale fitting;
- colored point cloud with declared mask and confidence settings.

Use held-out scenes for held-out generalization examples.
State whether priors are exact or corrupted and whether depth was supplied.
Keep Sim(3)-aligned shape results in a separately labeled panel.
-->

<table>
<tr><td align="center">
<br><br>
<strong>Figure 3 — Geometry, depth and camera comparisons</strong><br>
Native metric outputs with clearly identified observations and GT
<br><br>
<em>Qualitative results will be added here.</em>
<br><br>
</td></tr>
</table>

See the paper for the experimental protocols, results and limitations.

## Training

### Data and configuration

The provided Stage-1 configuration uses:

```text
datasets/splits/tartanair_v1_train
datasets/splits/vkitti2_train
datasets/splits/tum_train
datasets/splits/c3vd_train
```

Annotation caches are configured separately under `datasets/annotations/`.

Before training, check:

- resolved dataset and annotation-cache paths;
- clean and noisy prior availability;
- image/depth/pose conventions and units;
- initialization checkpoint;
- PRC and scale configuration;
- GPU count, accumulation and experiment directory.

With `use_cache=True`, changing include/exclude settings does not rebuild
existing annotation caches.

### Stage 1: matched C1 and C2 training

The supplied recipe uses three GPUs, 24 nominal image slots per GPU,
gradient accumulation 4 and two epochs.

C1:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
accelerate launch \
  --multi_gpu \
  --num_processes 3 \
  --mixed_precision bf16 \
  train_vpggt.py \
  --config configs/abl_C1_omnivggt_noisy.py
```

C2:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
accelerate launch \
  --multi_gpu \
  --num_processes 3 \
  --mixed_precision bf16 \
  train_vpggt.py \
  --config configs/abl_C2_prc_full.py
```

C1 disables PRC; C2 enables it.

Changing the GPU count changes the execution configuration.
Check optimizer-update and batch accounting before describing a different
launch as the same training recipe.

### Stage 2: metric-scale training

The supplied scale recipe initializes from C2 and jointly trains the
existing network and scale branch:

```bash
C2_CKPT="/path/to/C2/model.safetensors" \
VPGGT_SCALE_TAG="new_experiment_tag" \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --mixed_precision bf16 \
  train_vpggt.py \
  --config configs/abl_scale.py
```

| Setting | Supplied recipe |
|---|---:|
| GPUs | 4 |
| Nominal image slots per GPU | 24 |
| Gradient accumulation | 3 |
| Epochs | 2 |
| Backbone/geometric-head LR | `1e-5` |
| Patch-embedding LR | `5e-6` |
| Scale-branch LR | `2e-5` |
| Warmup steps | 500 |
| Final cosine LR multiplier | 0.1 |
| Scale-loss weight | 1 |
| Minimum depth target support | 100 pixels |

The metric GT, pose-prior and depth-prior flags are enabled in this recipe.

Useful diagnostics include:

```text
scale_supervised_samples
scale_depth_target_count
scale_pose_target_count
scale_depth_pose_gap
scale_loss_report
scale_input_pose_fraction
scale_input_depth_fraction
```

Enabling scale loss in a configuration is not a substitute for checking
that training contains valid scale-supervised samples.

### Resume

Use checkpoints containing the progress metadata saved by the training script.
The resume checks cover execution settings such as world size, accumulation
and refinement count.

For scale-stage resume, `abl_scale.py` reads `VPGGT_SCALE_RESUME`.

Preserve the resolved configuration; checkpoint directory names alone do
not establish training progress.

## Evaluation

### Scope

`inference.py` is a demo, export and replay tool.

`eval/eval_prior_pose.py` implements the supplied Stage-1 v3.5 pose and
scale-aligned-depth protocol.

**Do not pass a full Stage-2 scale-enabled checkpoint to the Stage-1 evaluator
and remove scale keys merely to make loading succeed.**

Native metric demo diagnostics are not a replacement for a declared
metric benchmark protocol.

### Current manifest

```text
configs/eval_stage1_domains.txt
```

Columns:

```text
role name data_root noise_profile fps z_far has_imu png_depth_divisor
```

Current entries:

| Role | Name | Data root | Noise profile | FPS | z_far |
|---|---|---|---|---:|---:|
| dev | v2 | `datasets/processed/tartanair_v2` | `inertial_consumer` | 10 | 500 |
| dev | vkitti-eval | `datasets/splits/vkitti2_test` | `odometric_wheel` | 10 | 655 |
| dev | tum-eval | `datasets/splits/tum_test` | `inertial_handheld` | 30 | 10 |
| dev | c3vd-eval | `datasets/splits/c3vd_test` | `em_tracker` | 30 | 0.15 |

The `dev` role is a suite grouping, not a synonym for the training split.

The current manifest contains no `final` rows.
`RUN_TEST=1` requires the corresponding final-scope manifest entries.

For historical experiments, use their saved manifest snapshots rather
than assuming the current file was used.

### Dry run

```bash
C2="/path/to/C2/model.safetensors"

DRY_RUN=1 EVAL_PART=main \
bash vpggt/scripts/eval_suite.sh \
  C2 "$C2" "--use_prior_init" \
  outputs/bench_stage1_new/abl
```

### Released-weight problem study

```bash
BENCH_ROOT=outputs/bench_stage1_new \
bash vpggt/scripts/eval_problem.sh
```

This evaluates the released OmniVGGT weights through the local adapter
with PRC off, then A1 with PRC on.

It does not automatically run every external baseline.

### Trained C1 and C2

```bash
C1="/path/to/C1/model.safetensors"
C2="/path/to/C2/model.safetensors"

EVAL_PART=main CUDA_VISIBLE_DEVICES=0 \
bash vpggt/scripts/eval_suite.sh \
  C1 "$C1" "" outputs/bench_stage1_new/abl

EVAL_PART=main CUDA_VISIBLE_DEVICES=1 \
bash vpggt/scripts/eval_suite.sh \
  C2 "$C2" "--use_prior_init" outputs/bench_stage1_new/abl
```

Use matching manifests, corruption settings, windows and evaluator revisions.

### Additional controls

Supported `EVAL_PART` values:

```text
main robust core stress all
```

Other controls include:

```text
EVAL_MANIFEST
EVAL_SEED
MAX_SCENES
WINDOWS_PER_SCENE
AMP
RUN_TEST
NONE_ONLY
SAVE_GLB
VIS_SCENES
WANDB_EVAL
```

Accepted values and defaults are defined in `eval_suite.sh`.

**Coverage units differ:**

```text
inference.py:             percentages in [0,100]
Stage-1 evaluator:        fractions in [0,1]
```

### Tables and analysis

```bash
python eval/make_tables.py \
  --bench outputs/bench_stage1_new \
  --out outputs/bench_stage1_new/tables
```

Released-weight problem study:

```bash
python eval/analyze_problem.py \
  --bench outputs/bench_stage1_new/problem \
  --out outputs/bench_stage1_new/analysis \
  --pin c9c3772b \
  --plots
```

Use the actual released checkpoint hash if it differs.

Retain raw records and failure cases.
Archive superseded runs outside recursively scanned benchmark roots.

## Troubleshooting

### The script reports `inference_complete`, but export failed

That status records completion of the model-inference stage.
A later GT-loading or export error does not necessarily invalidate saved predictions.

Fix the export issue and use `--saved_run`; do not automatically rerun the model.

### A depth folder was supplied, but depth indices are empty

Automatic discovery found no matching depth files.

Check:

- directory existence;
- frame stems;
- filename template;
- supported `.npy` / `.png` format.

The script warns and continues with `D=0` in automatic mode.
Use `--depth_ratio 100` for strict full-depth coverage.

### GT is absent from the plots

For folder inputs, provide `--gt_camera_folder` and/or `--gt_depth_folder`
when creating the run, and select an appropriate `--gt_compare` mode.

An input camera folder is not automatically a diagnostic GT folder.

### A mask directory is missing

An explicit `--mask_dir` is strict.
Create the correct mask files or omit the option when masks are not intended.

Do not replace an FOV mask with a near-black RGB threshold.

### The trajectory starts do not all coincide

Check which plot you are viewing and the corresponding
`trajectory_alignment.json`.

The no-scale-fit metric plot uses a reference camera pose.
The Sim(3) shape diagnostic fixes the first corresponding GT/prediction center
while fitting rotation and scale.

A noisy supplied prior may legitimately retain a different initial center.

### The viewer connects and disconnects

A disconnect alone does not identify the cause.

Check the Python process, server errors, SSH/proxy state, browser console,
WebGL context and available memory.

Try a smaller display cap or local replay.

Viser `persistent messages` counts retained state messages, not points,
transferred megabytes or remaining download progress.

### Only camera frustums are visible

Try:

1. hiding cameras;
2. selecting one point frame;
3. increasing point size;
4. reducing the display cap;
5. inspecting depth, coordinates and confidence numerically.

Do not infer the cause from the dataset name alone.

### Metric output is missing

Check that the run completed and that the checkpoint contains the scale branch.

Use `--pred_space raw` for a checkpoint without metric output.
Do not initialize missing scale weights randomly at inference.

### Replay tries to access the original dataset

Use `--gt_compare none` when GT is unnecessary.

For portable GT comparison or GT reconstruction, transfer complete
`targets.npz` together with the run bundle.

### xFormers is unavailable

A warning alone does not establish incorrect predictions.
Inspect subsequent errors and actual runtime/memory before changing the
experiment environment.

### A removed flag is rejected

These are not supported by the current entry point:

```text
--mask_black_bg
--mask_white_bg
--display_mask_dir
--display_mask_template
--display_mask_resize
--mask_sky
--background_mode
--no_frustum_images
--display_max_depth
```

Use `--mask_dir` and, when needed, `--mask_template`.

### A shell flag is reported as a command

Every continued shell line must end with `\`, with no trailing comment or
other characters after it.

### Thread environment variables are malformed

Use valid values for the diagnostic process:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python inference.py --help
```

## Reproducibility and Limitations

- PRC does not guarantee that every supplied prior is preserved or improved.
- A shared output scale does not guarantee consistency between the camera,
  depth and pointmap heads.
- Exact full-coverage priors are oracle-conditioned inputs.
- Full-coverage exact-depth experiments test observation preservation rather
  than RGB-only depth estimation.
- GT-fitted Sim(3) and median-aligned depth results are shape diagnostics,
  not native metric accuracy.
- Demo and benchmark preprocessing may differ; compare actual input tensors
  before mixing their scores.
- Depth cutoffs are protocol settings, not sensor-range claims.
- GT-derived masks, known FOV masks and predicted semantic masks are different
  information sources.
- Train/test claims require actual scene/cache membership checks, including
  the scale-training stage.
- This repository provides geometric inference and analysis tools, not a
  complete online SLAM or world-model system.

For reported results, preserve checkpoint identity, code revision, resolved
configuration, frame identities, supplied observation indices, noise
provenance, unit conventions, validity rules and alignment methods.

## Citation

If you use VPGGT in your research, please cite:

```bibtex
@article{wu2026vpggt,
  title         = {Deep Prior Learning for Embodied Perception},
  author        = {Wu, Yimou and Guo, Jiaxin and Liu, Yun-hui and Li, Zheng},
  journal       = {arXiv preprint arXiv:2610.05531},
  year          = {2026},
  eprint        = {2610.05531},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.05531v1}
}
```

## License

Project code is provided under the MIT License; see [LICENSE](LICENSE).

Third-party code, pretrained checkpoints and datasets retain their respective
licenses. Refer to the applicable model card and dataset terms rather than
assuming that the project code license covers every artifact.

## Acknowledgments

VPGGT builds on the work and open-source contributions of:

- [VGGT](https://github.com/facebookresearch/vggt)
- [OmniVGGT](https://github.com/Livioni/OmniVGGT-official)
- [CUT3R](https://github.com/CUT3R/CUT3R)
- [Viser](https://github.com/nerfstudio-project/viser)

We also appreciate
[MapAnything](https://github.com/facebookresearch/map-anything)
as a reference for accessible inference documentation and presentation.

Contributions that improve reproducibility, input adapters, documentation
and test coverage are welcome.