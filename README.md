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

## 🚀 Quick Start
```python
import torch
from safetensors.torch import load_file
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from visual_util import load_images_and_cameras

device = "cuda"
model = VPGGT(use_prior_init=True)                       # PRC on; set False for the OmniVGGT path
sd = load_file("checkpoints/OmniVGGT.safetensors")      # or a VPGGT checkpoint
model.load_state_dict(sd, strict=False); model.to(device).eval()

images, extrinsics, intrinsics, depthmaps, masks, depth_idx, cam_idx = load_images_and_cameras(
    image_folder="example/office/images/", camera_folder="example/office/cameras/", depth_folder=None, target_size=518)
# cam_idx: frames that carry a (possibly noisy, metric) pose prior; frame 0 must be among them.
with torch.no_grad():
    pred = model.inference(images=images.to(device), extrinsics=extrinsics.to(device), intrinsics=intrinsics.to(device),
                           depth=depthmaps.to(device), mask=masks.to(device),
                           depth_prior_index=depth_idx, camera_prior_index=cam_idx, num_iterations=4)
extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
```
CLI (viser) — identical to OmniVGGT: `python inference.py --image_folder ... [--camera_folder ...] [--depth_folder ...] [--save_glb]`.
Input format, optional folders and the "first image must carry camera info" rule are inherited unchanged from OmniVGGT.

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