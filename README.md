<div align="center">

<h1>Deep Prior Learning for Embodied Perception</h1>
<h2>VPGGT</h2>

<p>
  <a href="https://arxiv.org/abs/2610.05531v1">
    <img src="https://img.shields.io/badge/arXiv-2610.05531v1-b31b1b"
         alt="arXiv paper">
  </a>
  <a href="https://yimouwu.com/vpggt/">
    <img src="https://img.shields.io/badge/Project-Website-green"
         alt="Project website">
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

</div>

## Overview

VPGGT extends OmniVGGT/VGGT with explicit camera-prior access during
refinement and a prior-conditioned metric-scale branch.

The implementation supports RGB images with optional camera and depth
observations. Camera observations contain intrinsics and poses together.

The main components are

- synthetic pose-prior corruption for training and controlled evaluation;
- a parameter-free Prior Residual Connection in the camera head;
- a global scale token conditioned on available metric normalization
  statistics.

PRC does not guarantee that refinement preserves or improves a supplied
prior. A shared output scale does not by itself enforce consistency between
camera, depth and pointmap predictions.

`inference.py` is the unified demo, export and replay entry point.
It is not a replacement for the fixed-protocol evaluator.

## Installation

### GPU inference and training

Run from the repository root.

```bash
conda create -n vpggt python=3.10
conda activate vpggt

python -m pip install \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
mkdir -p checkpoints
```

Use the project's tested environment for reproducing existing experiments.
Do not upgrade dependencies in an active experiment environment without
recording the change.

Useful environment checks are

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import importlib.metadata as m; print('viser', m.version('viser'))"
python inference.py --help
```

If a thread environment variable is malformed, use valid values for the
specific diagnostic process rather than editing the training environment.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python inference.py --help
```

### Local replay

The current `inference.py` imports PyTorch at module level, so PyTorch must
be installed even when replay does not execute a model.

A replay environment requires

- Python;
- NumPy;
- Pillow;
- PyTorch;
- Viser;
- Matplotlib when generating diagnostic images;
- trimesh only when exporting GLB.

Use the same Viser version as the machine that produced the demo when
possible. Record the actual installed version rather than assuming a
version number.

## Quick start

### 1. Run inference and open the viewer on the same machine

The following example uses a CUDA-capable machine and a processed
TartanAir-V2 scene.

The checkpoint path is a project-local example, not an automatically
downloaded release.

```bash
CKPT="outputs/vpggt-prc-scale-tail-g4-b24a3-20260921-183418/checkpoint-epoch-2/model.safetensors"
SCENE="datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000"
OUT="outputs/paper_vis/af2e_C100_D0_demo"

python -u inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset tartanair_v2 \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --out_dir "$OUT" \
  --pred_space raw \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve \
  --port 8080
```

Open the following address in a browser on that machine.

```text
http://127.0.0.1:8080
```

This example supplies RGB, intrinsics and camera poses.
It supplies no depth observations to the model.

`--pred_space raw` selects relative/model-gauge geometry for visualization.
It does not disable the scale token inside a scale-enabled checkpoint.

The point cap and confidence threshold are explicit display settings.
They do not change the numerical predictions stored in the run directory.

Every new inference run requires a new or empty output directory.

### 2. RGB-only inference

Use the same checkpoint and scene but a different output directory.

```bash
python -u inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset tartanair_v2 \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 0 \
  --depth_ratio 0 \
  --out_dir outputs/paper_vis/af2e_RGB_demo \
  --pred_space raw \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve
```

GT may still be loaded after inference for diagnostic panels.
That does not make GT a model input.

For an image-only folder with no diagnostic GT files, use `--no_gt`.

### 3. Full camera and depth observations

```bash
python -u inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset tartanair_v2 \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 100 \
  --pose_is_metric \
  --depth_is_metric \
  --out_dir outputs/paper_vis/af2e_C100_D100_demo \
  --pred_space metric \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve
```

With exact depth supplied on every view, depth evaluation primarily tests
preservation of the observations. It is not RGB-only depth prediction or
completion of unobserved views.

### 4. C3VD example

This command assumes preprocessing has already converted depth and
translations to metres.

```bash
python -u inference.py \
  --scene_dir datasets/processed/c3vd/cecum_t1_a \
  --checkpoint "$CKPT" \
  --dataset c3vd \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --out_dir outputs/paper_vis/c3vd_C100_D0_demo \
  --pred_space metric \
  --mask_black_bg \
  --conf_percentile 20 \
  --max_points 1000000 \
  --camera_size_ratio 0.004 \
  --serve
```

`--mask_black_bg` is display-only RGB filtering. It is not a substitute for
the input depth-validity mask and can also remove genuinely dark surfaces.

### 5. TUM RGB-D example

```bash
python -u inference.py \
  --scene_dir datasets/processed/tum/rgbd_dataset_freiburg3_walking_xyz \
  --checkpoint "$CKPT" \
  --dataset tum \
  --start 100 \
  --end 160 \
  --stride 3 \
  --max_frames 20 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --out_dir outputs/paper_vis/tum_C100_D0_demo \
  --pred_space metric \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve
```

This selects source-list positions 100, 103, ..., 157.

## Advanced options

### Frame selection

Source positions index the naturally sorted RGB file list. They are not
necessarily the integer IDs embedded in filenames.

```bash
--start 0 --end 28 --stride 3 --max_frames 10
```

selects

```text
0, 3, 6, 9, 12, 15, 18, 21, 24, 27
```

`end` is exclusive.

```bash
--start 0 --end 270 --stride 10 --max_frames 24
```

selects 24 positions from 0 through 230. It does not include 240, 250 or 260
because the frame cap is applied after striding.

Explicit positions override start/end/stride/max_frames.

```bash
--frames 0 3 9 15 24 40
```

`--max_frames 0` removes the additional frame cap. This can substantially
increase inference memory and runtime.

### Prior coverage

Camera and depth ratios use percentages in `inference.py`.

| Setting | Meaning |
|---|---|
| `--camera_ratio 0 --depth_ratio 0` | RGB only |
| `--camera_ratio 100 --depth_ratio 0` | RGB and cameras on every selected view |
| `--camera_ratio 50 --depth_ratio 0` | Cameras on the first approximately half of the selected views |
| `--camera_ratio 0 --depth_ratio 100` | RGB and depth observations |
| `--camera_ratio 100 --depth_ratio 100` | RGB, cameras and depth observations |

Ratios select a prefix using Python's rounding rule.

```python
indices = list(range(round(S * ratio / 100.0)))
```

For exact coverage, use explicit local window indices.

```bash
--camera_indices 0 2 4 6 8 \
--depth_indices 1 5 9
```

Explicit indices override the corresponding ratio.
Whenever camera priors are supplied, local view 0 must have a camera prior.

Coverage is not input accuracy. A 100% depth-view ratio does not mean every
pixel has valid observed depth.

### Metric flags and output space

These options have different responsibilities.

| Option | Responsibility |
|---|---|
| `--pose_to_m` | Converts stored pose translations to metres |
| `--depth_to_m` | Converts decoded depth values to metres |
| `--pose_is_metric` | Declares that supplied pose scale is metric |
| `--depth_is_metric` | Declares that supplied depth scale is metric |
| `--scale auto/on/off` | Controls model construction and must match checkpoint keys |
| `--pred_space auto/raw/metric` | Chooses which saved prediction archive is exported or viewed |

For a scale-enabled checkpoint, use `--pred_space raw` when only relative
geometry is wanted. Do not pass `--scale off` to a checkpoint containing
the scale branch.

Metric flags affect scale-token conditioning. Because that token
participates in global attention, changing these flags can also affect
raw geometry. Do not change them merely to switch display units.

`auto` prefers the metric archive when one exists.

### Depth limits

New inference requires a depth upper limit when it reads supplied depth
or separately loads diagnostic GT.

| Dataset preset | Demo/evaluation upper limit in metres |
|---|---:|
| `tartanair_v2` | 500 |
| `vkitti2` | 655 |
| `tum` | 10 |
| `c3vd` | 0.15 |

Explicit arguments override presets.

The VKITTI2 preset assumes centimetre-encoded PNG files and additionally
sets

```bash
--depth_template '{stem}_depth.png' --depth_png_scale 100
```

If your processed VKITTI2 depth is already stored in metre-valued NPY files,
override the template.

```bash
--dataset vkitti2 --depth_template '{stem}_depth.npy'
```

The configured cutoff is an evaluation policy, not a claim about the
maximum physical depth or sensor range.

Do not change benchmark thresholds based on observed performance.
Sensitivity analyses should use separately named protocols and outputs.

### Image-only folders

An ordinary PNG folder can be used without camera or depth files.

```bash
python inference.py \
  --scene_dir /path/to/images \
  --rgb_glob '*.png' \
  --rgb_suffix '.png' \
  --checkpoint "$CKPT" \
  --camera_ratio 0 \
  --depth_ratio 0 \
  --no_gt \
  --out_dir outputs/paper_vis/my_images \
  --pred_space raw \
  --serve
```

Use an explicit RGB glob that excludes unrelated PNG files.

## Processed input format

### Full observations

```text
scene/
├── 000000_rgb.png
├── 000000_cam.npz
├── 000000_depth.npy
├── 000000_mask.npy
├── 000003_rgb.png
├── 000003_cam.npz
├── 000003_depth.npy
└── ...
```

Default camera keys are

```text
camera_pose          [4,4], OpenCV camera-to-world
camera_intrinsics    [3,3]
```

Use `--pose_convention w2c` only if the stored matrices are world-to-camera.

Depth must represent camera Z-depth, not Euclidean range along the ray.

The optional mask file uses positive values for valid pixels.

### Partial observations

For model input, only selected prior views need their corresponding files.

```text
scene/
├── 000000_rgb.png
├── 000000_cam.npz
├── 000003_rgb.png
├── 000003_depth.npy
├── 000006_rgb.png
└── 000006_cam.npz
```

For this three-view example

```bash
--frames 0 1 2 --camera_indices 0 2 --depth_indices 1 --no_gt
```

The indices refer to the selected-window order.

Without `--no_gt`, the script separately attempts to load complete camera
and depth targets for every selected view. Partial-input demos without
complete diagnostic targets therefore need `--no_gt`.

### Depth decoding

NPY depth is interpreted as

```text
loaded_depth * depth_to_m
```

PNG depth is interpreted as

```text
loaded_pixel_value / depth_png_scale * depth_to_m
```

`depth_png_scale` must be explicitly positive for PNG depth.

This generic PNG reader does not decode every possible dataset format.
In particular, bit-reinterpreted half-float PNG and linearly encoded depth
PNG are different formats. Preprocess them correctly before use.

### Inspection

```bash
python inference.py \
  --inspect \
  --dataset tartanair_v2 \
  --scene_dir "$SCENE"
```

Inspection does not load a model. It reports file shapes and depth
statistics, but does not establish the physical units or pose convention.

## Saved outputs and replay

A completed run can contain

```text
run/
├── inputs.npz
├── predictions_raw.npz
├── predictions_metric.npz
├── targets.npz
├── run.json
└── assets/
    ├── predictions_raw/
    └── predictions_metric/
```

- `inputs.npz` records the selected images, supplied priors, masks and indices.
- `predictions_raw.npz` stores unscaled model outputs.
- `predictions_metric.npz` is present when the scale branch is enabled.
- `targets.npz` is created only when GT loading is requested and succeeds.
- `run.json` stores arguments, checkpoint identity and inference metadata.
- Assets are generated only when their required inputs are available.

`status=inference_complete` confirms the inference stage, not necessarily
that every later visualization/export operation succeeded.

### Replay on the same machine

```bash
RUN="outputs/paper_vis/af2e_C100_D100_zfar500"

CUDA_VISIBLE_DEVICES="" python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --no_export \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve \
  --port 8080
```

Replay does not load a model or rerun inference.
It does not apply metric scaling again.

Do not pass inference-only options during replay, including

```text
--checkpoint --scene_dir --dataset --frames --start --end
--camera_ratio --depth_ratio --z_far --prc --scale
```

To change the input observations, start a new inference run.

### Raw geometry

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space raw \
  --no_export \
  --serve
```

Raw geometry is in arbitrary model units. It is not a new prediction from
a scale-disabled model.

### GT reconstruction

Run this in another terminal.

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --view_source gt \
  --no_export \
  --max_points 1500000 \
  --serve \
  --port 8081
```

GT reconstruction uses GT depth, GT intrinsics and GT poses.

Prediction reconstruction uses predicted depth, predicted intrinsics and
predicted poses unless `--use_point_map` is specified.

Two viewers are independently centered. Matching screenshot viewpoints
does not perform inter-model geometric registration.

### Point-head output

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --use_point_map \
  --no_export \
  --max_points 1500000 \
  --serve
```

This is a different geometry source, not a repair of the predicted poses.
GT mode does not support the point-head option.

### A single portable prediction file

```bash
python inference.py \
  --view_npz /path/to/predictions_metric.npz \
  --no_export \
  --serve
```

The selected file determines the output space, so omit `--pred_space`.
A lone NPZ does not automatically provide GT comparisons.

## Remote server viewing

A local GPU user can skip this section.

For a remote server, keep the default localhost binding and forward the
port through SSH.

Run on the local computer and keep the terminal open.

```bash
ssh -N \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -L 8080:127.0.0.1:8080 \
  -L 8081:127.0.0.1:8081 \
  -p SSH_PORT USER@SERVER
```

Replace `SSH_PORT`, `USER` and `SERVER` with the actual SSH connection
details. The SSH port is not the Viser port.

On the server, run the replay command from the previous section.
Open the forwarded address on the local computer.

```text
http://127.0.0.1:8080
```

Start with an explicit point cap. For example

```bash
--max_points 500000 --conf_percentile 25
```

Increase it after confirming the connection and rendering are stable.

A WebSocket disconnect does not uniquely identify a network problem.
Also inspect

- whether the Python process is still alive;
- server stderr;
- browser developer-console errors;
- WebGL context loss or browser memory exhaustion;
- SSH/proxy connection status;
- whether a small point cloud works.

Do not assume that a particular point count always transfers within a
fixed number of seconds.

## Download and replay locally

Local replay preserves the same Python Viser GUI, including confidence
controls, frame selection, camera navigation, screenshots and measurements.

It removes the remote WebSocket transfer but does not remove browser,
RAM or GPU rendering limits.

### 1. Verify the bundle on the server

```bash
RUN="outputs/paper_vis/af2e_C100_D100_zfar500"

ls -lh \
  "$RUN/run.json" \
  "$RUN/inputs.npz" \
  "$RUN/targets.npz" \
  "$RUN/predictions_raw.npz" \
  "$RUN/predictions_metric.npz"

python -c "import importlib.metadata as m; print(m.version('viser'))"
```

If GT is not needed, `--no_gt` during replay avoids loading targets.
For GT viewing without the original dataset, transfer `targets.npz`.

### 2. Transfer from the local terminal

```bash
mkdir -p vpggt_local/runs
cd vpggt_local

rsync -av --progress \
  --exclude 'assets/' \
  -e "ssh -p SSH_PORT" \
  USER@SERVER:/root/autodl-tmp/vpggt/outputs/paper_vis/af2e_C100_D100_zfar500 \
  runs/

rsync -av --progress \
  -e "ssh -p SSH_PORT" \
  USER@SERVER:/root/autodl-tmp/vpggt/inference.py \
  .
```

The resulting layout is

```text
vpggt_local/
├── inference.py
└── runs/
    └── af2e_C100_D100_zfar500/
        ├── inputs.npz
        ├── targets.npz
        ├── predictions_raw.npz
        ├── predictions_metric.npz
        └── run.json
```

`scp -r -P SSH_PORT` can be used when rsync is unavailable.
Do not use `--delete` for this transfer.

### 3. Install local dependencies

Create a separate environment. Replace `SERVER_VISER_VERSION` with the
version printed on the server.

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install \
  numpy pillow matplotlib \
  "viser==SERVER_VISER_VERSION"
```

Linux/Windows CPU PyTorch example

```bash
python -m pip install torch==2.7.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

macOS example

```bash
python -m pip install torch==2.7.0
```

Optional GLB export

```bash
python -m pip install trimesh
```

Windows users can use a native Python environment or WSL. The shell
commands shown here use Bash syntax.

### 4. Start the local viewer

```bash
python inference.py \
  --saved_run runs/af2e_C100_D100_zfar500 \
  --pred_space metric \
  --no_export \
  --conf_percentile 25 \
  --max_points 1500000 \
  --serve
```

Open

```text
http://127.0.0.1:8080
```

No model weights or dataset directory are required when all requested
replay inputs are in the bundle.

To regenerate diagnostic PNGs locally, remove `--no_export`.
This is optional; it is not required to open the viewer.

To display all valid points, use `--max_points 0` after confirming the
local machine can handle the scene.

## Viewer controls

| Control | Action |
|---|---|
| Drop lowest confidence (%) | Changes the confidence percentile threshold |
| Point frames | Displays all frames or one selected frame |
| Point budget | Enables/disables the configured positive display cap |
| Point size / scene radius | Changes rendered point size |
| Camera size / scene radius | Changes frustum size |
| Show cameras | Hides/shows camera frustums |
| Go to selected camera | Moves the viewing camera to a predicted/GT camera |
| Reset overview | Restores the overview or supplied viewpoint |
| Save screenshot | Saves PNG and viewing-camera metadata |

Clicking a frustum also jumps to that camera.

If its image plane blocks the scene, turn off `Show cameras`.

Confidence is a model output used for ranking points. It is not guaranteed
to be a calibrated probability of correctness or a semantic sky mask.

The current code does not implement these OmniVGGT-demo flags

```text
--mask_sky
--background_mode
--no_frustum_images
--display_max_depth
```

Do not copy them into a VPGGT command.

## Metric output and measurements

### Scale is applied once

For the learned scale factor `s`

```text
metric depth        = s * raw depth
metric translations = s * raw translations
metric pointmaps    = s * raw pointmaps
```

Rotations and intrinsics are unchanged by this conversion.

`predictions_metric.npz` is already scaled. Do not multiply its geometry
or derived distances by `metric_scaling_factor` again.

A metric unit declaration is not an accuracy guarantee.

### Scale diagnostics

Relevant fields include

| Field | Meaning |
|---|---|
| `metric_scaling_factor` | Predicted raw-to-metric factor |
| `scale_prior_valid` | Whether each supplied modality is usable for metric conditioning |
| `scale_token_inputs` | Recorded normalization factors, coverage and validity |
| `median_alignment_factors_per_frame` | GT/pred depth median ratios |
| `native_metric_absrel_per_frame_DIAGNOSTIC` | Unaligned metric depth errors |
| `trajectory_sim3_DIAGNOSTIC` | GT-fitted shape diagnostic, not native metric accuracy |

Recorded factors can remain nontrivial when the corresponding metric
flag is false. In that case the encoder uses a placeholder rather than
treating the recorded factor as valid metric evidence.

Camera coverage is a provided-view fraction.
Scale-encoder depth coverage is the valid supplied-pixel fraction over
all S*H*W positions.

Do not confuse input normalization factors with the prediction-dependent
depth/pose scale targets used by the scale loss.

### Reproducible pixel-pair measurement

Specify

```text
frameA uA vA frameB uB vB
```

Coordinates refer to the processed image grid, not the original image or
browser screenshot.

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --measure 0 180 210 0 340 210 \
  --distance_unit cm \
  --no_export \
  --serve
```

For C3VD, `--distance_unit mm` may be more convenient.

Use the same endpoints with GT reconstruction for a diagnostic comparison.

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --view_source gt \
  --measure 0 180 210 0 340 210 \
  --distance_unit cm \
  --no_export
```

The GUI also accepts endpoints and displays marked RGB previews.

Measurements

- use full numerical geometry, not the displayed point subset;
- are Euclidean chord distances, not surface geodesics;
- remain in arbitrary units for raw predictions;
- may be invalid for moving objects measured across different frames;
- must be labelled as estimates when derived from predictions.

Positive finite depth at a pixel does not prove the pixel belongs to a
reliable physical surface.

## Depth-image exports

For a metric run with GT available, the two prediction PNG types use the
same metric depth values and display range but different masks.

| Directory | Contents |
|---|---|
| `rgb/` | Processed RGB |
| `depth_input/` | Actually supplied depth views |
| `depth_gt/` | Separate GT diagnostic targets |
| `depth_pred_native/` | Unaligned numerical prediction colorized on its own valid support |
| `depth_pred/` | Prediction shown on GT-valid support |
| `depth_compare/` | RGB, GT and prediction comparison panels |
| `depth_float/` | Native numerical predicted depth arrays |

GT-invalid pixels in `depth_pred/` are rendered black.
They are not predictions of a sky-segmentation head.

For raw runs, `depth_pred/` comparison panels use explicitly labelled
per-frame median alignment. `depth_pred_native/` remains unaligned.

Consequently, the mask-only explanation applies to the metric case with
a shared display range, not to every possible raw export.

GT, input depth and predicted depth are different arrays even when exact
full-coverage observations make their valid values closely related.

For scientific figures, state whether the visualization uses

- native prediction support;
- supplied observation masks;
- GT-valid support;
- predicted semantic masks;
- confidence filtering.

Do not describe a GT validity mask as an inferred sky mask.

## PLY and GLB export

```bash
python inference.py \
  --saved_run "$RUN" \
  --pred_space metric \
  --no_export \
  --conf_percentile 25 \
  --max_points 1500000 \
  --save_ply \
  --save_glb
```

GLB export requires trimesh.

Outputs are written under a new session directory inside

```text
<run>/assets/<prediction-stem>/pred_view_<timestamp>/
```

Current exports contain point geometry and RGB.
They do not contain the interactive Python GUI or measurement labels.

The current PLY writer does not save confidence or frame IDs.
Therefore a PLY exported after filtering cannot recover discarded points
or reproduce the Viser confidence slider.

GLB point-primitive support varies between viewers. For the same
interactive experience, use the NPZ bundle and local Viser replay.

Exports are created from the command-line display settings before serving.
Changing a slider later does not automatically rewrite an already
exported PLY/GLB.

## Generating noisy camera-pose priors

### Training caches

The training loader reads cached noisy pose versions from the annotation
directory.

```text
noisy_extrinsics_v1.joblib
noisy_extrinsics_v2.joblib
noisy_extrinsics_v3.joblib
noisy_extrinsics_v4.joblib
```

The configured clean probability is 0.2. Otherwise one available noisy
trajectory version is selected for the entire multi-view item.

The training configurations require the requested noisy caches to exist.
Do not regenerate or overwrite caches used by completed experiments
without creating a new experiment lineage.

Check the local generator before running it.

```bash
python vpggt/scripts/generate_noisy_priors.py --help
```

For the generator interface used in this project

```bash
python vpggt/scripts/generate_noisy_priors.py --n_versions 5
```

Versions 1–4 are requested by the current training configuration.
A generated version 5 is not automatically the evaluation corruption.

Do not type square-bracket documentation syntax such as `[--overwrite]`
into a shell. Only use an overwrite option after checking its help and
backing up the existing caches.

### Frozen noisy priors for the demo

The demo consumes an NPZ with

```text
stems    [N]
c2w_m    [N,4,4]
```

The pose convention is OpenCV camera-to-world with translations in metres.
Intrinsics are still read from the scene camera files.

The following server-side example reuses the evaluator's scene loading
and synthetic corruption functions. It corrupts the full trajectory before
the demo selects its window.

```bash
SCENE="datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000"
PRIOR="outputs/frozen_priors/af2e_seed4242_level1.npz"

python - "$SCENE" "$PRIOR" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

from eval.eval_prior_pose import load_scene, scene_key
from vpggt.datasets.utils.sensor_noise import (
    SENSOR_PROFILES,
    scale_noise_profile,
    corrupt_trajectory,
)

scene, output = sys.argv[1:]
output = Path(output)
metadata_path = output.with_suffix(".json")

if output.exists() or metadata_path.exists():
    raise SystemExit("Refusing to overwrite frozen prior files")

frames, c2w, intrinsics, ids = load_scene(scene)
stems = [Path(rgb).name.rsplit("_rgb", 1)[0] for rgb, _ in frames]

seed = 4242
fps = 10.0
level = 1.0
profile_name = "inertial_consumer"
profile = scale_noise_profile(SENSOR_PROFILES[profile_name], level)

rng = np.random.default_rng([seed, scene_key(scene), 1])
noisy = corrupt_trajectory(
    c2w.copy(),
    profile,
    default_dt=1.0 / fps,
    rng=rng,
    sample_grade=False,
)
noisy = np.asarray(noisy, dtype=np.float64)

if noisy.shape != c2w.shape or not np.isfinite(noisy).all():
    raise RuntimeError("Invalid corrupted trajectory")
if len(stems) != len(set(stems)):
    raise RuntimeError("Duplicate frame stems")

output.parent.mkdir(parents=True, exist_ok=True)
with output.open("xb") as f:
    np.savez_compressed(
        f,
        stems=np.asarray(stems),
        c2w_m=noisy,
    )

with metadata_path.open("x", encoding="utf-8") as f:
    json.dump({
        "scene": str(Path(scene).resolve()),
        "seed": seed,
        "fps": fps,
        "profile_name": profile_name,
        "level": level,
        "profile": profile,
        "sample_grade": False,
        "scope": "full trajectory before window selection",
    }, f, indent=2, default=str)

print(output)
PY
```

This uses the evaluator's canonical-scene identity assumptions.
Run it from the repository root with the expected dataset layout.

Then run a new demo

```bash
python inference.py \
  --scene_dir "$SCENE" \
  --checkpoint "$CKPT" \
  --dataset tartanair_v2 \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --camera_prior_npz "$PRIOR" \
  --pose_is_metric \
  --out_dir outputs/paper_vis/af2e_noisy_C100_D0 \
  --pred_space metric \
  --serve
```

For other datasets, use the corresponding profile and nominal frame rate
from the frozen evaluation manifest. Do not change only the dataset name
while retaining an unrelated corruption profile.

The demo `--seed` controls display subsampling. It does not generate pose
noise.

## Training

### Before training

Verify

- the resolved training configuration;
- the actual annotation-cache paths;
- clean and corrupted pose-cache availability;
- dataset units and validity masks;
- initialization checkpoint identity;
- output experiment directory;
- number of GPUs and gradient accumulation;
- the intended PRC and scale settings.

With `use_cache=True`, changing include/exclude arguments does not rebuild
the existing annotation cache.

Do not run split/cache rebuilding tools against completed experiments
without preserving the original manifests and files.

### Stage 1

The supplied stage-1 recipe uses three GPUs, 24 nominal image slots per
GPU, accumulation 4 and two epochs.

C1

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
accelerate launch \
  --multi_gpu \
  --num_processes 3 \
  --mixed_precision bf16 \
  train_vpggt.py \
  --config configs/abl_C1_omnivggt_noisy.py
```

C2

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
Use distinct experiment names for new runs and preserve the resolved config.

Changing the GPU count changes the execution configuration and may change
the number of optimizer updates. Do not describe a two-GPU launch as a
reproduction of the three-GPU recipe without checking the resulting
schedule and batch accounting.

### Stage 2

The supplied scale recipe starts from C2 weights and jointly trains the
existing network and scale branch.

```bash
C2_CKPT="outputs/abl-C2-prc-full-g3-b24a4-alloc1/checkpoint-epoch-2/model.safetensors" \
VPGGT_SCALE_TAG="new_experiment_tag" \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --mixed_precision bf16 \
  train_vpggt.py \
  --config configs/abl_scale.py
```

Main settings in `abl_scale.py`

| Setting | Value |
|---|---:|
| GPUs in the supplied recipe | 4 |
| Nominal image slots per GPU | 24 |
| Accumulation | 3 |
| Epochs | 2 |
| Backbone/geometric-head LR | 1e-5 |
| Patch-embedding LR | 5e-6 |
| Scale-branch LR | 2e-5 |
| Warmup | 500 steps |
| Final cosine LR multiplier | 0.1 |
| Scale-loss weight | 1 |
| Minimum depth target support | 100 pixels |

The metric GT, pose-prior and depth-prior flags are enabled in this config.

The zero-initialized conditioning projection should not be confused with
zero-initialization of the entire scale branch.

Useful scale diagnostics include

```text
scale_supervised_samples
scale_depth_target_count
scale_pose_target_count
scale_depth_pose_gap
scale_loss_report
scale_input_pose_fraction
scale_input_depth_fraction
```

A config enabling scale loss is not a substitute for checking that the
training logs contain valid supervised samples.

### Resume

Use checkpoints containing the progress metadata written by the training
script.

The script validates world size, accumulation, refinement count and other
resume settings. Do not infer progress from a checkpoint directory name.

For scale-stage resume, `abl_scale.py` reads `VPGGT_SCALE_RESUME`.
Keep the original run configuration and follow the script's resume checks.

## Evaluation

### Stage-1 protocol

`eval/eval_prior_pose.py` implements the supplied v3.5 pose and
scale-aligned-depth protocol.

It does not evaluate the full scale-enabled checkpoint.
Do not pass the Stage-2 checkpoint to this evaluator and remove its scale
keys merely to make loading succeed.

The manifest is

```text
configs/eval_stage1_domains.txt
```

Its columns are

```text
role name root profile fps z_far has_imu png_divisor
```

The current manifest contains `dev` rows.
`RUN_TEST=1` requires actual `final` rows and is not automatically supported
by a dev-only manifest.

### Dry run first

```bash
C2="outputs/abl-C2-prc-full-g3-b24a4-alloc1/checkpoint-epoch-2/model.safetensors"

DRY_RUN=1 EVAL_PART=main \
bash vpggt/scripts/eval_suite.sh \
  C2 "$C2" "--use_prior_init" \
  outputs/bench_stage1_new/abl
```

This prints commands and checks the declared inputs without running model
inference.

### Released-weight problem study

```bash
BENCH_ROOT=outputs/bench_stage1_new \
bash vpggt/scripts/eval_problem.sh
```

The supplied script evaluates released OmniVGGT weights through the local
adapter with PRC off, then A1 with PRC on.

It does not automatically run every external baseline.

### Trained C1 and C2

```bash
C1="outputs/abl-C1-omnivggt-noisy-g3-b24a4-alloc1/checkpoint-epoch-2/model.safetensors"
C2="outputs/abl-C2-prc-full-g3-b24a4-alloc1/checkpoint-epoch-2/model.safetensors"

EVAL_PART=main CUDA_VISIBLE_DEVICES=0 \
bash vpggt/scripts/eval_suite.sh \
  C1 "$C1" "" outputs/bench_stage1_new/abl

EVAL_PART=main CUDA_VISIBLE_DEVICES=1 \
bash vpggt/scripts/eval_suite.sh \
  C2 "$C2" "--use_prior_init" outputs/bench_stage1_new/abl
```

Use the same frozen manifest and evaluator revision for matched comparisons.

### Additional suites

Supported `EVAL_PART` values are

```text
main robust core stress all
```

Other controls include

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

Defaults and accepted values are defined in `eval_suite.sh`.

Unlike the demo, evaluator coverage ratios use fractions in [0,1], not
percentages in [0,100].

### Tables and read-only analysis

```bash
python eval/make_tables.py \
  --bench outputs/bench_stage1_new \
  --out outputs/bench_stage1_new/tables
```

For the released-weight problem study

```bash
python eval/analyze_problem.py \
  --bench outputs/bench_stage1_new/problem \
  --out outputs/bench_stage1_new/analysis \
  --pin c9c3772b \
  --plots
```

Use the actual released checkpoint hash if it differs.
`analyze_problem.py` is scoped to the released OmniVGGT/A1 comparison.

Published rows should retain

- checkpoint hash;
- evaluator revision;
- input and window identities;
- coverage settings;
- corruption seed and profile;
- depth validity and alignment rules;
- failure records;
- raw pair/frame measurements.

Archive superseded runs outside every recursively scanned benchmark root.
A directory named `_superseded` is not automatically ignored.

Do not delete raw records merely because a newer run exists.

## Troubleshooting

### A flag is reported as a command

Every continued shell line must end with `\`, with no trailing comment or
other characters after it.

Correct

```bash
python inference.py \
  --saved_run "$RUN" \
  --serve \
  --port 8080 \
  --max_points 1500000
```

### NameError for DATASET_PRESETS

Define `DATASET_PRESETS` at module scope, not inside `make_parser()`.

### Only run.json exists

Inspect

```bash
cat "$RUN/run.json"
```

If its status is `failed`, inference may have stopped before writing input
or prediction archives. Fix the recorded error and use a new output
directory. Do not assume this is a path problem.

### Depth color range is extremely large

Inspect the actual supplied depth and its validity mask.
A large finite value can pass a finite/positive-only check.

A display-range change does not repair contaminated model inputs.
Preserve the original run as a diagnostic and rerun with the correct
input depth policy.

### Only camera frustums are visible

Try these separately

1. Hide cameras.
2. Select a single point frame.
3. Increase point size.
4. Reduce the point cap for transfer/rendering diagnostics.
5. Inspect numerical depth, point coordinates and confidence.
6. Compare raw and metric archives from the same run.
7. Check browser console and server errors.

Do not infer the cause from the dataset name alone.

### Different frames do not align

Depth accuracy and pose accuracy are separate.
Inspect per-frame clouds, camera errors and point-head output.
A good single-frame depth panel does not establish a consistent multi-view
reconstruction.

### Metric output is missing

Check whether inference completed and whether the checkpoint actually
contains the scale branch.
Use `--pred_space raw` for a no-scale checkpoint.

### Replay needs remote data

Transfer `targets.npz` if GT is requested.
Otherwise use `--no_gt`, or view a single prediction NPZ.

### xFormers warning

A warning is not itself evidence of incorrect predictions.
Keep the tested environment, inspect subsequent errors and measure actual
runtime/memory before changing attention dependencies.

## Reproducibility and reporting

The demo and benchmark can differ in cropping, resize implementation,
depth thresholds and masks. Compare actual tensors before mixing their
scores.

Training depth preprocessing includes dataset-specific invalidation and
percentile thresholding. Evaluation uses its declared fixed support.
A percentile operation with tied values does not necessarily remove
exactly 2% of pixels.

C3VD's published Z-depth representation is clamped to 100 mm.
The current protocol retains valid encoded values under the configured
0.15 m upper limit. Near-cap sensitivity should be reported as a separate
analysis rather than silently changing the benchmark.

Full-coverage exact-prior experiments are oracle-conditioned tests.
Unseen-scene claims should be supported by actual split and training-cache
audits, including the scale-training stage.

## 🤝 Citation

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

## 📄 License

MIT License — see [LICENSE](LICENSE).


## 🙏 Acknowledgments

- [VGGT](https://github.com/facebookresearch/vggt) — Visual Geometry Grounded Transformer (Meta AI)
- [OmniVGGT](https://github.com/Livioni/OmniVGGT-official) — Omni-modality extension of VGGT
- [CUT3R](https://github.com/CUT3R/CUT3R) — Training pipeline and dataset preprocessing
- [viser](https://github.com/nerfstudio-project/viser) — 3D visualization server