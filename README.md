<div align="center">

<h1>VPGGT: Deep Prior Learning for Embodied Perception</h1>

<p><strong>3D perception from images and optional geometric priors, with learned metric scale.</strong></p>

<p>
  <a href="https://arxiv.org/abs/2610.05531v1">Paper</a> ·
  <a href="https://yimouwu.com/vpggt/">Project Page</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#visualization-and-replay">Visualization</a>
</p>

<p>
  <a href="https://yimouwu.com/">Yimou Wu</a>,
  <a href="https://wrld.github.io/">Jiaxin Guo</a>,
  <a href="https://www4.mae.cuhk.edu.hk/peoples/liu-yun-hui/">Yun-hui Liu</a><sup>†</sup>,
  <a href="https://www.surgery.cuhk.edu.hk/profile.asp?alias=lizheng">Zheng Li</a><sup>†</sup>
</p>

<p>The Chinese University of Hong Kong &nbsp;&nbsp;·&nbsp;&nbsp; <sup>†</sup>&nbsp;Corresponding authors</p>

</div>

## Overview

**VPGGT combines RGB images with optional camera and depth observations to
predict dense geometry and camera parameters.** It extends OmniVGGT/VGGT
with:

- **Prior Residual Connection:** explicit access to camera priors during refinement.
- **Prior-conditioned metric scale:** a learned global factor for depth,
  camera translations and pointmaps.
- **A unified inference workflow:** numerical export, GT comparisons,
  interactive visualization and replay without another model forward pass.

Camera observations contain intrinsics and poses together. Observations
may be supplied on all views or only selected views.

![VPGGT overview](assets/VPGGT_overview.png)


If VPGGT is useful for your work, consider giving this repository a star ⭐
and citing our paper.

## Installation

Run from the repository root:

```bash
conda create -n vpggt python=3.10 -y
conda activate vpggt

python -m pip install \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
mkdir -p checkpoints
```

New inference currently requires CUDA. Saved-result replay does not require
CUDA or model weights.

### Checkpoint

The examples below expect a **scale-enabled VPGGT checkpoint** at:

```text
checkpoints/VPGGT.safetensors
```

The inference script loads a local checkpoint; it does not download one
automatically. For a checkpoint without the scale branch, select
`--pred_space raw` instead.

<!-- RELEASE: add the verified model download link, SHA256 and weight license. -->

## Quick Start

All examples below save results and then start a persistent viewer.
Run them independently. Use a new output directory for each new inference.

### 1. Images only

Put your images in `my_scene/images/`, then run:

```bash
python -u inference.py \
  --image_folder my_scene/images \
  --checkpoint checkpoints/VPGGT.safetensors \
  --max_frames 10 \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/rgb \
  --serve \
  --host 0.0.0.0 \
  --port 8080
```

Open `http://127.0.0.1:8080` on the same machine, or
`http://SERVER_IP:8080` from a machine with network access.

The viewer remains running until `Ctrl+C`. Omit `--serve` for headless export.
Use `--host 127.0.0.1` when access should be local only.

### 2. Images, cameras and depth

```bash
python -u inference.py \
  --image_folder my_scene/images \
  --camera_folder my_scene/cameras \
  --depth_folder my_scene/depths \
  --checkpoint checkpoints/VPGGT.safetensors \
  --max_frames 10 \
  --camera_ratio 100 \
  --depth_ratio 100 \
  --pose_is_metric \
  --depth_is_metric \
  --z_far 10 \
  --gt_compare none \
  --pred_space metric \
  --out_dir outputs/demo/rgb_camera_depth \
  --serve \
  --host 0.0.0.0 \
  --port 8080
```

This example requires camera and depth files for every selected view.
It assumes metre-valued NPY depth; `10` is an example depth cutoff.

For camera-only inference, remove `--depth_folder` and `--depth_is_metric`,
and set `--depth_ratio 0`.

### 3. C3VD example with masks and GT comparison

For an already-preprocessed scene in the project's test split:

```bash
python -u inference.py \
  --scene_dir datasets/splits/c3vd_test/cecum_t4_a \
  --checkpoint checkpoints/VPGGT.safetensors \
  --dataset c3vd \
  --frames 0 3 6 9 12 15 18 21 24 27 \
  --camera_ratio 100 \
  --depth_ratio 0 \
  --pose_is_metric \
  --mask_dir datasets/splits/c3vd_test/cecum_t4_a \
  --gt_compare both \
  --pred_space metric \
  --out_dir outputs/demo/c3vd \
  --serve \
  --host 0.0.0.0 \
  --port 8080
```

This supplies clean cameras but no depth observations. GT depth is loaded
separately for comparison.

For ordinary folders, use `--gt_camera_folder` and `--gt_depth_folder`
to declare diagnostic targets. An input camera folder is not automatically GT.

<!-- FIGURE: show RGB, native metric depth and camera trajectories.
![Qualitative results](assets/qualitative_results.png)
-->

## Input Formats

### Folder input

```text
my_scene/
├── images/000000.png
├── cameras/000000.txt       # optional; NPZ also supported
├── depths/000000.npy        # optional; encoded PNG also supported
└── masks/000000.npy         # optional; enabled with --mask_dir
```

### Processed input

```text
scene/
├── 000000_rgb.png
├── 000000_cam.npz
├── 000000_depth.npy
└── 000000_mask.npy
```

Key conventions:

| Input | Format |
|---|---|
| Camera TXT | `3×4` or `4×4` pose followed by `3×3` intrinsics |
| Camera NPZ | `camera_pose` and `camera_intrinsics` |
| Pose | OpenCV camera-to-world by default |
| Depth | Camera Z-depth; NPY values multiplied by `--depth_to_m` |
| PNG depth | Pixel value divided by `--depth_png_scale`, then multiplied by `--depth_to_m` |
| Mask | Original RGB grid; zero invalid, positive valid |

Selected RGB images must have the same original resolution. Depth and mask
files must match their RGB grid. Intrinsics are updated during resizing.

- Files are matched by stem.
- Ratios use percentages in `[0,100]`.
- `--camera_indices` and `--depth_indices` select exact window-local views.
- Nonempty camera observations must include selected view `0`.
- Masks are only discovered when `--mask_dir` is supplied.
- `--mask_rgb_input` additionally zeros invalid RGB before model inference.

Run `python inference.py --help` for all options.

## Outputs

```text
run/
├── inputs.npz
├── predictions_raw.npz
├── predictions_metric.npz       # scale-enabled checkpoints
├── targets.npz                 # when diagnostic GT is loaded
├── run.json
└── assets/<prediction-stem>/export_<timestamp>/
    ├── rgb/
    ├── depth_float/
    ├── valid_mask/
    ├── depth_pred_native/
    ├── depth_compare/
    ├── cameras.npz
    ├── cameras.json
    └── trajectory_*.png
```

- **Numerical results:** `predictions_*.npz` and `depth_float/`.
- **Camera results:** prediction archives store W2C extrinsics;
  `cameras.npz/json` contain explicitly named C2W poses.
- **GT diagnostics:** generated when the required targets are available.
- **Metric scale:** already applied in `predictions_metric.npz`; do not apply it again.
- **Trajectory inspection:** use the `no_scale_fit` plot for native metric
  comparison. GT-fitted Sim(3) plots are shape diagnostics.

<!-- FIGURE: use the paper's actual PRC and metric-scale architecture.
![VPGGT method](assets/method.png)
-->

## Visualization and Replay

Open a saved result without rerunning inference:

```bash
python -u inference.py \
  --saved_run outputs/demo/rgb \
  --pred_space metric \
  --gt_compare none \
  --no_export \
  --max_points 0 \
  --serve \
  --host 0.0.0.0 \
  --port 8080
```

`--max_points 0` displays all valid points without a point-count cap.
Use a positive limit if needed. Display filtering does not modify saved predictions.

The viewer supports confidence filtering, frame selection, camera navigation,
screenshots and pixel-pair distance measurements.

Useful options:

| Option | Purpose |
|---|---|
| `--gt_compare auto/none/pose/depth/both` | Select diagnostic targets |
| `--view_source gt` | View complete cached GT geometry |
| `--use_point_map` | View point-head output instead of depth unprojection |
| `--save_ply` / `--save_glb` | Export the selected point cloud |
| `--measure 0 180 210 0 340 210` | Measure two processed-image pixel endpoints |
| `--distance_unit m/cm/mm` | Change metric measurement display units |

GLB export requires `trimesh`. Measurement coordinates must lie inside the
processed image and valid support.

For local replay, copy `inference.py` and the saved run. Install NumPy,
Pillow, Matplotlib and Viser; include `targets.npz` if GT is needed.

## Training and Evaluation

| Task | Entry point / configuration |
|---|---|
| Training | `train_vpggt.py` |
| Stage-1 C1 | `configs/abl_C1_omnivggt_noisy.py` |
| Stage-1 C2 / PRC | `configs/abl_C2_prc_full.py` |
| Stage-2 metric scale | `configs/abl_scale.py` |
| Stage-1 evaluation | `vpggt/scripts/eval_suite.sh` |
| Evaluation manifest | `configs/eval_stage1_domains.txt` |

Preserve the supplied experiment configurations when reproducing results.
The demo is not the fixed-protocol evaluator. Do not pass a scale-enabled
Stage-2 checkpoint to the Stage-1 evaluator.

PRC and metric scale do not guarantee improvement for every input.
Report supplied observations, masks and alignment methods with results.

## Citation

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
[MapAnything](https://github.com/facebookresearch/map-anything), [PoW3R](https://github.com/naver/pow3r), [DUSt3R](https://github.com/naver/dust3r), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [VGGSfM](https://github.com/facebookresearch/vggsfm), [PoseDiffusion](https://github.com/facebookresearch/PoseDiffusion)
as a reference for accessible inference documentation and presentation.

Contributions that improve reproducibility, input adapters, documentation
and test coverage are welcome.