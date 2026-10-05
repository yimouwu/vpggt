<div align="center">
<h1>Deep Prior Learning for Embodied Scene Reconstruction and Tracking</h1>
<a href="#"><img src="https://img.shields.io/badge/Paper-VPGGT-red"></a>
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging_Face-VPGGT-yellow"></a>

[Yimou Wu](https://yimouwu.com), [Jiaxin Guo](https://wrld.github.io), [Yun-hui Liu†](https://www4.mae.cuhk.edu.hk/peoples/liu-yun-hui/), [Zheng Li†](https://www.surgery.cuhk.edu.hk/profile.asp?alias=lizheng)

† Corresponding Author
</div>

## 🔍 Overview
**VPGGT** extends the VGGT/ family towards embodied systems whose pose priors are **real sensor
dead-reckoning** (IMU, wheel odometry, EM/optical trackers) rather than ground truth. Two problems are studied:
1. **Noisy Prior Formulation** — training and evaluating with priors that follow physical error laws
   (time drift, distance drift, i.i.d.) on four platforms, plus a measurement-level IMU strap-down prior on TartanAir-V2.
2. **Prior Dilution** — per-layer token conditioning does not transmit a prior faithfully (with a GT pose prior,
   OmniVGGT reaches RTA@5 92.5 / RTA@2 67.7 on held-out TartanAir-V2, and it can be pulled *below* a real IMU prior).

The mechanism under study is the **Prior Residual Connection (PRC)**: the prior enters the camera head's *output
space* as an identity path (zero parameters); the pretrained refinement operator corrects it. **Metric scale** is
recovered in closed form from any metric prior (pose or depth); a detached **scale readout head** (Stage S) covers
windows without a metric prior. All numbers regenerate from `outputs/bench` with full provenance.

(## 📏 Metric scale
alpha (metres per model-gauge unit) is read out in closed form from whatever metric evidence exists — a metric pose
prior on ≥2 anchored frames (sim(3) fit) or a metric depth prior on ≥1 frame (ratio of sums); pose and depth share
the VGGT gauge, so both estimate the same alpha and their agreement is reported. A detached scale readout head
(Stage S) is consulted only for windows without a metric prior; it is a vision prior, not a measurement.
`--scale_policy priority` (depth > pose > learned) is the default; `fuse` is inverse-variance in log space.)

> Status: mechanism paper in progress. Released checkpoints, paper link and final numbers: **[TODO]**.

## 🔧 Installation
```bash
conda create -n vpggt python=3.10 && conda activate vpggt
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
mkdir -p checkpoints  # OmniVGGT.safetensors (https://huggingface.co/Livioni/OmniVGGT), VGGT-1B.pt (facebook/VGGT-1B)
```









## 🚀 Inference and Visualization

`inference.py` is the single entry point for:

- new VPGGT inference;
- new inference using the official OmniVGGT implementation;
- CPU replay of saved predictions;
- GT depth + GT cameras + GT intrinsics reconstruction;
- PNG asset export;
- camera-frustum navigation;
- reproducible pixel-pair distance annotations.

The old `inference_paper.py` and `diagnose_scene.py` are superseded.

This is a scene/window demo and diagnostic tool.
It is not a replacement for the fixed-manifest quantitative evaluator.

### 1. New VPGGT inference

Run from the repository root:

```bash
CKPT="outputs/vpggt-prc-scale-tail-g4-b24a3-20260921-183418/checkpoint-epoch-2/model.safetensors"

CUDA_VISIBLE_DEVICES=0 python inference.py \
  --model vpggt \
  --scene_dir datasets/processed/tum/rgbd_dataset_freiburg3_walking_xyz \
  --checkpoint "$CKPT" \
  --prc on \
  --scale auto \
  --start 100 \
  --end 160 \
  --stride 3 \
  --max_frames 20 \
  --camera_ratio 100 \
  --depth_ratio 100 \
  --pose_is_metric \
  --depth_is_metric \
  --pose_to_m 1 \
  --depth_to_m 1 \
  --z_far 1000 \
  --amp off \
  --out_dir outputs/paper_vis/tum_C100_D100_f100_160_s3 \
  --serve \
  --port 8080
```

This selects 20 source-list positions:

```text
100, 103, 106, ..., 157
```

`end` is exclusive. Positions refer to the naturally sorted RGB file list,
not necessarily the numerical frame ID embedded in a filename.

A new inference run requires a new or empty output directory.

### 2. Precisely select input frames

Sixty consecutive frames:

```bash
--start 100 --end 160 --stride 1 --max_frames 60
```

Sixty frames at source stride 3:

```bash
--start 100 --end 280 --stride 3 --max_frames 60
```

No additional frame cap inside a specified interval:

```bash
--start 100 --end 160 --stride 3 --max_frames 0
```

Explicit source-list positions, in the desired model input order:

```bash
--frames 100 103 109 118 130 145
```

When `--frames` is specified, it overrides
`start/end/stride/max_frames`.

Do not send an entire long sequence unintentionally:
`--max_frames 0` can substantially increase inference memory and runtime.

### 3. Input conditions

RGB only:

```bash
--camera_ratio 0 --depth_ratio 0
```

RGB + exact camera priors:

```bash
--camera_ratio 100 --depth_ratio 0 --pose_is_metric
```

RGB + exact camera and depth priors:

```bash
--camera_ratio 100 --depth_ratio 100 \
--pose_is_metric --depth_is_metric
```

RGB + frozen noisy camera priors:

```bash
--camera_ratio 100 --depth_ratio 0 \
--camera_prior_npz /path/to/frozen_noisy_priors.npz \
--pose_is_metric
```

External camera-prior contract:

```text
stems:  [N] frame stems
c2w_m:  [N,4,4] OpenCV camera-to-world matrices, translations in meters
```

External priors are supplied inputs, not evaluation targets.
GT is loaded separately from the original processed scene.

By default, ratios select a prefix of the selected window:

```python
n = round(number_of_selected_frames * ratio / 100)
indices = list(range(n))
```

Use explicit local window indices when exact coverage matters:

```bash
--camera_indices 0 3 7 \
--depth_indices 1 5
```

Explicit indices override their corresponding ratios.
Camera-prior indices must include local frame 0.

Metric flags declare the meaning of available observations.
They do not create missing observations and do not perform unit conversion.

### 4. Replay saved predictions: no inference

```bash
CUDA_VISIBLE_DEVICES="" python inference.py \
  --saved_run outputs/paper_vis/tum_C100_D100_f100_160_s3 \
  --serve \
  --port 8080
```

Replay:

- does not load a model or checkpoint;
- does not change the selected frames or supplied priors;
- does not apply metric conversion again;
- prefers `predictions_metric.npz` when available;
- uses the saved `targets.npz`, or creates it from the recorded scene
  configuration for legacy runs.

Select the saved output explicitly:

```bash
--pred_space raw
```

or:

```bash
--pred_space metric
```

The latter fails if no metric prediction archive exists.

Inference-only options such as `--start`, `--scene_dir`,
`--camera_ratio`, and `--checkpoint` are rejected in replay mode.
To change those settings, start a new inference run.

For faster repeated viewing after the assets already exist:

```bash
CUDA_VISIBLE_DEVICES="" python inference.py \
  --saved_run outputs/paper_vis/tum_C100_D100_f100_160_s3 \
  --no_export \
  --serve
```

### 5. GT reconstruction

```bash
CUDA_VISIBLE_DEVICES="" python inference.py \
  --saved_run outputs/paper_vis/tum_C100_D100_f100_160_s3 \
  --view_source gt \
  --no_export \
  --serve \
  --port 8081
```

This displays:

```text
GT depth + GT intrinsics + GT camera poses
```

It does not run the network.

The default prediction viewer instead uses:

```text
predicted depth + predicted intrinsics + predicted camera poses
```

Use `--use_point_map` to inspect the prediction's point head.
GT mode does not support `--use_point_map`.

### 6. Official OmniVGGT on the same processed scene

```bash
OMNI_ROOT="$(realpath ../OmniVGGT-official)"
OMNI_CKPT="$OMNI_ROOT/checkpoints/OmniVGGT.safetensors"

CUDA_VISIBLE_DEVICES=1 python inference.py \
  --model omnivggt \
  --omni_root "$OMNI_ROOT" \
  --checkpoint "$OMNI_CKPT" \
  --scene_dir datasets/processed/tum/rgbd_dataset_freiburg3_walking_xyz \
  --start 100 --end 160 --stride 3 --max_frames 20 \
  --camera_ratio 100 \
  --depth_ratio 100 \
  --pose_is_metric \
  --depth_is_metric \
  --pose_to_m 1 \
  --depth_to_m 1 \
  --z_far 1000 \
  --amp off \
  --out_dir outputs/paper_vis/omni_tum_C100_D100_f100_160_s3 \
  --serve \
  --port 8082
```

For RGB-only, change both ratios to zero.
For camera-only, use camera_ratio=100 and depth_ratio=0.

Do not pass VPGGT-only options `--prc`, `--scale`, or
`--num_iterations` to the official OmniVGGT branch.

Ordinary OmniVGGT output is stored in arbitrary units.
Supplying metric priors does not, by itself, turn the saved raw output into
a metric reconstruction.

### 7. Viewer controls

- Click a camera frustum to jump to that camera.
- Alternatively select a camera and press `Go to selected camera`.
- The GUI displays the corresponding RGB image.
- `Point frames` selects all frames or one frame.
- Point and camera sizes are independently adjustable.
- Confidence filtering is a display operation.
- `Show cameras` hides/shows frustums.
- `Save screenshot` exports a PNG and viewpoint JSON.
- `Reset overview` restores the default or supplied viewpoint.

If the selected frustum's image plane obstructs the view after jumping,
turn off `Show cameras`.

Default point budget:

```text
max_points = 0: unlimited
```

A budget is enabled only when explicitly requested:

```bash
--max_points 2000000
```

Filtering is applied before optional point subsampling.
The point budget never changes numerical predictions or inference frame count.

Restore a saved camera viewpoint:

```bash
--viewpoint_json /path/to/screenshots/<capture>.json
```

This restores the viewing camera, not an inter-model geometric alignment.
Do not assume that different reconstructions share a coordinate gauge.

### 8. Distance annotations

A measurement specifies two pixels in the processed input grid:

```text
frameA uA vA frameB uB vB
```

Example:

```bash
CUDA_VISIBLE_DEVICES="" python inference.py \
  --saved_run outputs/paper_vis/tum_C100_D100_f100_160_s3 \
  --measure 0 120 140 0 360 140 \
  --distance_unit cm \
  --no_export \
  --serve
```

Repeat `--measure` to add more pairs.

The GUI also provides:

- `A: frame,u,v`;
- `B: frame,u,v`;
- two RGB previews with marked pixels;
- `Add distance annotation`.

Measurements use the full numerical geometry, not the displayed point subset.
Invalid depth pixels are rejected.

For metric predictions, annotations are shown in m/cm/mm.
For arbitrary-scale predictions, distances remain in arbitrary units.

The metric factor is not applied again.
Distances from predictions are estimates, not guaranteed physical ground truth.

Measurement records contain:
- local frame indices and frame stems;
- pixel coordinates;
- native 3D coordinates;
- distance and units;
- geometry source;
- absence of GT scale alignment.

Screenshot PNGs include distance annotations.
PLY/GLB export contains the point cloud, not the GUI or text labels.

### 9. Processed scene format

Default layout:

```text
scene/
├── 000000_rgb.png
├── 000000_depth.npy
├── 000000_cam.npz
├── 000000_mask.npy        # optional
└── ...
```

Camera NPZ defaults:

```text
camera_pose:        [4,4], OpenCV C2W
camera_intrinsics:  [3,3]
```

Depth must represent camera Z-depth.
Units must be verified from preprocessing, not guessed from filenames.

NPY depth:

```text
loaded_depth * depth_to_m
```

PNG depth:

```text
loaded_uint_depth / depth_png_scale * depth_to_m
```

For verified centimeter-encoded PNG depth, for example:

```bash
--depth_template '{stem}_depth.png' \
--depth_png_scale 100 \
--depth_to_m 1
```

Do not apply the PNG divisor to NPY depth that is already in meters.

For JPEG RGB:

```bash
--rgb_glob '*_rgb.jpg' --rgb_suffix '_rgb.jpg'
```

Inspect a scene without loading a model:

```bash
python inference.py \
  --inspect \
  --scene_dir /path/to/processed/scene
```

### 10. Parameter reference

#### Inference and frame selection

| Parameter | Default | Meaning |
|---|---:|---|
| `--model` | `vpggt` | `vpggt` or official `omnivggt` |
| `--scene_dir` | unset | 一个 processed scene，不是整个数据集根目录 |
| `--checkpoint` | unset | 新推理使用的 checkpoint |
| `--out_dir` | unset | 新 run 的输出目录，禁止覆盖非空目录 |
| `--omni_root` | unset | 官方 OmniVGGT 仓库路径 |
| `--prc` | `on` | VPGGT PRC 开关；应与实验设置一致 |
| `--scale` | `auto` | 根据 checkpoint keys 判断 scale branch；不允许丢弃不匹配的 keys |
| `--amp` | `off` | `off` 或 `bf16` |
| `--num_iterations` | `4` | VPGGT refinement 次数 |
| `--start` | `0` | source-list 起点，包含 |
| `--end` | scene end | source-list 终点，不包含 |
| `--stride` | `3` | source-list 抽帧间隔 |
| `--max_frames` | `10` | 抽帧后的数量上限；`0` 不截断 |
| `--frames` | unset | 明确指定 source-list positions，覆盖以上四项 |
| `--target_width` | `518` | 处理后宽度，必须能被 14 整除；高度按比例取 14 的倍数 |

#### Priors and data interpretation

| Parameter | Default | Meaning |
|---|---:|---|
| `--camera_ratio` | `0` | 提供 K+pose 的视图百分比 |
| `--depth_ratio` | `0` | 提供 depth 的视图百分比 |
| `--camera_indices` | unset | selected-window 内的明确 camera-prior indices |
| `--depth_indices` | unset | selected-window 内的明确 depth-prior indices |
| `--camera_prior_npz` | unset | 冻结的外部 noisy/other pose priors |
| `--pose_is_metric` | false | 声明实际提供的 pose prior 含 metric scale |
| `--depth_is_metric` | false | 声明实际提供的 depth prior 含 metric scale |
| `--pose_to_m` | `1` | 位移数值转米的乘数 |
| `--depth_to_m` | `1` | 读入 depth 后转米的乘数 |
| `--depth_png_scale` | unset | PNG depth 解码除数；PNG 输入必须明确设置 |
| `--z_far` | no upper limit | 输入与诊断 GT 的深度上限；不是 viewer clipping plane |
| `--pose_convention` | `c2w` | 文件中的 pose convention |
| `--rgb_glob` | `*_rgb.png` | RGB 文件匹配规则 |
| `--rgb_suffix` | `_rgb.png` | 获取 frame stem 时去掉的后缀 |
| `--camera_template` | `{stem}_cam.npz` | Camera 文件模板 |
| `--depth_template` | `{stem}_depth.npy` | Depth 文件模板 |
| `--mask_template` | `{stem}_mask.npy` | 可选 mask 模板，正值为有效 |
| `--pose_key` | `camera_pose` | Camera NPZ 的 pose key |
| `--intrinsics_key` | `camera_intrinsics` | Camera NPZ 的 K key |

#### Replay, exports and visualization

| Parameter | Default | Meaning |
|---|---:|---|
| `--saved_run` | unset | 重放完整 run；不加载模型 |
| `--view_npz` | unset | 重放单个标准化 prediction NPZ；不自动加载 GT |
| `--inspect` | false | 仅检查输入文件 |
| `--pred_space` | `auto` | `auto/raw/metric`；auto 优先 metric 文件 |
| `--assets_dir` | `<run>/assets/<prediction-file-stem>` | PNG/轨迹资产目录 |
| `--no_gt` | false | 不读 GT；适合没有 GT 的图片目录 |
| `--no_export` | false | 跳过 RGB/depth/trajectory 资产生成 |
| `--view_source` | `pred` | viewer/测距/PLY/GLB 使用 `pred` 或 `gt` |
| `--use_point_map` | false | 使用 point head；默认 depth 反投影 |
| `--max_points` | `0` | 显示/点云导出上限；默认不限 |
| `--conf_percentile` | `0` | 过滤最低多少百分位 confidence |
| `--seed` | `4242` | 仅显示抽样 seed，不生成 pose corruption |
| `--mask_black_bg` | false | 仅显示端过滤黑背景 |
| `--mask_white_bg` | false | 仅显示端过滤白背景 |
| `--depth_vmin` | automatic | 固定 depth 色条下限 |
| `--depth_vmax` | automatic | 固定 depth 色条上限 |
| `--point_size_ratio` | `0.0005` | point size / display radius |
| `--camera_size_ratio` | `0.02` | frustum size / display radius |
| `--save_ply` | false | 导出显示条件下的点云 |
| `--save_glb` | false | 导出点云 GLB，需要 trimesh |
| `--serve` | false | 启动 Viser |
| `--host` | `127.0.0.1` | 默认仅本机监听 |
| `--port` | `8080` | Viser 端口 |
| `--capture_width` | `1600` | 截图宽度 |
| `--capture_height` | `900` | 截图高度 |
| `--viewpoint_json` | unset | 恢复保存的观看相机 |
| `--measure` | none | 两个 `frame,u,v`；可以重复指定 |
| `--distance_unit` | `m` | metric 测距显示单位，支持 m/cm/mm |

`point_size_ratio` supports [0.00005, 0.005].
`camera_size_ratio` supports [0.002, 0.15].
The GUI can change both without changing the geometry.

### 11. Output organization

```text
run/
├── inputs.npz                    # actual supplied inputs only
├── targets.npz                   # separate frozen GT snapshot
├── predictions_raw.npz
├── predictions_metric.npz        # only when metric conversion is available
├── run.json
└── assets/
    └── predictions_metric/       # or predictions_raw
        ├── rgb/
        ├── depth_input/           # supplied depth views only
        ├── depth_gt/
        ├── depth_pred/            # GT-supported comparison images
        ├── depth_pred_native/     # full valid native prediction, no GT alignment
        ├── depth_float/           # native predicted numerical depth
        ├── depth_compare/
        ├── cameras.npz
        ├── trajectories.npz
        ├── trajectory_prior_vs_gt.png
        ├── trajectory_prediction_no_scale_fit.png
        ├── trajectory_shape_sim3_DIAGNOSTIC.png
        ├── trajectory_pred_native.png
        ├── diagnostic.json
        ├── native_depth_display.json
        ├── export_settings.json
        └── pred_view_<session>/   # or gt_view_<session>
            ├── measurements.json
            ├── view_settings.json
            ├── cloud_vis.ply      # optional
            ├── cloud_vis.glb      # optional
            ├── cloud_display.json
            └── screenshots/
                ├── <capture>.png
                └── <capture>.json
```

Some artifacts require GT, a metric output, a nondegenerate trajectory,
or explicitly enabled export options.

All image assets use PNG; the script does not generate duplicate depth PDFs.

Important distinctions:

- `depth_input/`: actual supplied depth, absent for D=0.
- `depth_gt/`: evaluation/diagnostic targets, never implicitly supplied.
- `depth_pred_native/`: unaligned native prediction.
- `depth_pred/` and `depth_compare/`: common-GT-support diagnostic views;
  arbitrary-scale outputs are explicitly labelled per-frame median-aligned.
- `trajectory_prediction_no_scale_fit.png`: first-camera pose alignment only.
- `trajectory_shape_sim3_DIAGNOSTIC.png`: GT-fitted shape diagnostic,
  not metric-scale evidence.

For cross-model metric depth figures, set a common
`--depth_vmin/--depth_vmax`.

### 12. Remote access

Prefer an SSH tunnel with the default localhost binding:

```bash
ssh -L 8080:127.0.0.1:8080 user@server
```

Then open the local forwarded port in your browser.

Only use `--host 0.0.0.0` when direct network access is intended and protected.








## 🎲 Generating Noisy Pose Priors from GT
Error laws live in `vpggt/datasets/utils/sensor_noise.py` (`SENSOR_PROFILES`):
`inertial_consumer` / `inertial_handheld` (time drift), `odometric_wheel` (distance drift + ZUPT), `em_tracker/optical_tracker` (i.i.d.).
Heading drift acts about the gravity axis (estimated from the trajectory); a per-sequence device-grade multiplier
(log-uniform 0.6–1.8) exposes a continuum of prior qualities.
```bash
# offline priors for the 4 training domains (v1-4 train, v5 archived), written next to the annotation caches
python vpggt/scripts/generate_noisy_priors.py --n_versions 5 [--overwrite]
```
```python
from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory, scale_noise_profile
c2w_noisy = corrupt_trajectory(c2w_gt, SENSOR_PROFILES["inertial_consumer"], default_dt=0.1, rng=rng)  # [N,4,4], time-ordered, metric
```
TartanAir-V2 uses a **measurement-level** prior: `vpggt/datasets/utils/imu_dr.py` corrupts the shipped noise-free 100 Hz IMU
(`mems_consumer` / `mems_tactical` datasheet classes) and strap-down integrates it per window (`--prior imu` in eval).
Training windows draw ONE prior source per window (clean GT with `prior_clean_prob=0.2`, else one noisy version);
GT and noisy poses are never mixed inside a window. GT is always the supervision.

## 📦 Data
Follow CUT3R preprocessing. Training domains: TartanAir-v1 (aerial), VKITTI2 (vehicular), TUM RGB-D (handheld), C3VD (endoscopic).
TartanAir-V2 is evaluation-only. One module per dataset (`vpggt/datasets/{tartanair_v1,vkitti2,tum_rgbd,c3vd,tartanair_v2}.py`):
```bash
bash vpggt/scripts/inventory.sh > outputs/inventory.txt     # scene inventory (fills the held-out lists)
bash vpggt/scripts/make_splits.sh                           # symlink splits -> datasets/splits/<name>_{train,test}; rebuilds caches + noisy priors
python vpggt/datasets/tartanair_v1.py --viz 100 --views 8   # sanity visualization of one training item
```

## 🏋 Training — Architecture Ablation Candidates
| ID | config | PRC anchor | backbone | status |
|---|---|---|---|---|
| C1 | `configs/abl_C1_omnivggt_noisy.py` | off | trained | main — OmniVGGT architecture + Noisy Prior Formulation |
| C2 | `configs/abl_C2_prc_full.py` | on | trained | main |
| S | `configs/abl_S_scale_readout.py` | (winner) | frozen; scale head only | after the winner |
| C2-K2 (opt.) | `configs/abl_C2k2_prc_K2.py` | on (K=2) | trained | after the eval-side K sweep |
The token-injection path is OmniVGGT's, unchanged, in every candidate.
```bash
bash vpggt/scripts/run_abl.sh C2        # train on 2 GPUs, then run the full evaluation suite and rebuild tables
# or manually:
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train_vpggt.py --config configs/abl_C2_prc_full.py
```
Every run writes `outputs/<exp_name>/vpggt_meta.json` (flags, hparams, git rev); the evaluator refuses flag/checkpoint mismatches.

## 📊 Evaluation
```bash
bash vpggt/scripts/eval_problem.sh                                   # official OmniVGGT / VGGT / zero-training PRC
bash vpggt/scripts/eval_suite.sh C2 outputs/abl-C2-prc-full/checkpoint-epoch-2/model.safetensors "--use_prior_init"
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables
```
Rows: final @ coverage ratio (+ AA/AU/UU pair buckets), the prior itself (M*), IT0..IT{K-1}. Metrics: RRA/RTA@{2,5,15},
AUC@{15,30}, ATE (sim3), ATE_m / scale_err / AbsRel_m (metric readout; source = pose > depth > learned > none), AbsRel / δ<1.25.
Windows: (frames, stride) ∈ {(2,3),(10,1),(10,3),(10,5),(24,3),(24,5)}; V2 per environment × Easy/Hard, pooled into
pre-registered vision-hard / vision-easy strata (`strata.csv`, median split of the reference no-prior RTA@5); held-out
platform splits with platform-matched noise. Layout: `outputs/bench/{problem,abl}/<arch>__<data>__f<F>s<S>.{txt,jsonl}`,
tables in `outputs/bench/tables/`.

## 🖼 Visualization
```bash
python eval/export_prior_glb.py --scene datasets/processed/tartanair_v2/OldTownNight/Hard/P000 \
    --out outputs/glb/oldtownnight --variants vggt:none omnivggt:gt C2:imu prior:imu gt:gt
```
GLB filenames carry the window's RTA@5; `*_summary.txt` gives the caption numbers.

## 🗺 Roadmap
- [x] Noisy prior formulation (4 platforms) + measurement-level IMU prior on TartanAir-V2
- [x] Prior Residual Connection + zero-training probes
- [x] Benchmark protocol with provenance (arch / ckpt sha / flags / git); vision-hard strata
- [ ] Architecture ablation runs C1 / C2 (in progress); Stage S metric-scale readout on the winner
- [ ] Held-out platform splits finalized; few-shot platform adaptation
- [ ] Raw depth prior encoding (idealized GT depth in this work); streaming variant

## 🤝 Citation

```bibtex
@article{vpggt2025,
  title   = {Deep Prior Learning for Embodied Scene Reconstruction and Tracking},
  author  = {Yimou Wu, Jiaxin Guo, Yun-hui Liu, Zheng Li},
  journal = {arXiv preprint},
  year    = {2026}
}
```


## 📄 License

MIT License — see [LICENSE](LICENSE).


## 🙏 Acknowledgments

- [VGGT](https://github.com/facebookresearch/vggt) — Visual Geometry Grounded Transformer (Meta AI)
- [OmniVGGT](https://github.com/Livioni/OmniVGGT-official) — Omni-modality extension of VGGT
- [CUT3R](https://github.com/CUT3R/CUT3R) — Training pipeline and dataset preprocessing
- [viser](https://github.com/nerfstudio-project/viser) — 3D visualization server