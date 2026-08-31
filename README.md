<div align="center">
<!-- Logo placeholder: replace assets/vpggt_logo.png once available -->
<!-- <img src="assets/vpggt.png" alt="VPGGT Logo" width="120"/> -->

<h1>Deep Prior Learning for Embodied Scene Reconstruction and Tracking</h1>

<!-- Paper/arXiv links: fill in once submitted -->
<a href="#"><img src="https://img.shields.io/badge/Paper-VPGGT-red" alt="Paper PDF"></a>
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b" alt="arXiv"></a>
<a href="#"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging_Face-VPGGT-yellow" alt="Hugging Face"></a>

---

[Yimou Wu](https://yimouwu.com), [Jiaxin Guo](https://wrld.github.io), [Yun-hui Liu†](https://www4.mae.cuhk.edu.hk/peoples/liu-yun-hui/), [Zheng Li†](https://www.surgery.cuhk.edu.hk/profile.asp?alias=lizheng)

† Corresponding Author

</div>

<!-- Teaser figure placeholder: replace assets/teaser.png once available -->
<!-- <div align="center"><img src="assets/teaser.png" width="800"/></div> -->

---

## 🔍 Overview

**VPGGT** is a embodied foundation model that integrates **vision priors** (depth, camera intrinsics, pose) into the Visual Geometry Grounded Transformer framework via a dual-pathway **Prior Connection** mechanism. It achieves state-of-the-art performance on 3D reconstruction, depth estimation, and camera pose recovery across diverse scene types — with graceful degradation as prior quality varies.

---

## 🔧 Installation

```bash
conda create -n vpggt python=3.10
conda activate vpggt
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## 🚀 Quick Start

```python
import torch
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from visual_util import load_images_and_cameras

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = VPGGT().to(device)
from safetensors.torch import load_file
model.load_state_dict(load_file("checkpoints/VPGGT.safetensors"), strict=True)
model.eval()

# Load inputs
images, extrinsics, intrinsics, depthmaps, masks, depth_indices, camera_indices = \
    load_images_and_cameras(
        image_folder="example/office/images/",
        camera_folder=None,   # optional
        depth_folder=None,    # optional
        target_size=518
    )

inputs = {
    'images':           images.to(device),
    'extrinsics':       extrinsics.to(device),
    'intrinsics':       intrinsics.to(device),
    'depth':            depthmaps.to(device),
    'mask':             masks.to(device),
    'depth_prior_index':   depth_indices,
    'camera_prior_index':  camera_indices,
}

with torch.no_grad():
    predictions = model(**inputs)
```

### CLI Options

```bash
# Minimal — images only
python inference.py --image_folder example/office/images/

# Full options
python inference.py \
    --image_folder   example/office/images/ \
    --camera_folder  example/office/cameras/ \   # optional auxiliary cameras
    --depth_folder   example/office/depths/  \   # optional auxiliary depths
    --target_size    518 \
    \
    --use_point_map  \       # point map instead of depth-based points
    --mask_sky       \       # sky segmentation filter
    --mask_black_bg  \       # mask pixels with RGB sum < 16
    --mask_white_bg  \       # mask pixels with RGB > 240
    \
    --conf_threshold 25.0 \  # initial confidence threshold (%)
    --port           8080 \  # viser server port
    --background_mode \      # non-blocking server
    \
    --save_glb               # export as scene.glb
```

---

## 📊 Input Format

`image_folder` is required; `camera_folder` and `depth_folder` are **independently optional** — any subset combination is valid.

<details>
<summary>📁 Example folder layouts</summary>

```
example/infinigen/
├── cameras/   {26,33,81,91}_0_0001_0.txt   # all four
├── depths/    {26,33,81,91}_0_0001_0.npy
└── images/    {26,33,81,91}_0_0001_0.png
```

```
example/infinigen/
├── cameras/   {26,91}_0_0001_0.txt          # partial cameras
├── depths/    {33,81}_0_0001_0.npy          # partial depths
└── images/    {26,33,81,91}_0_0001_0.png
```

</details>

> **Note**: if any image carries auxiliary camera info, **the first image must include it**.  
> Poses follow OpenCV `camera-to-world` convention; depth maps must align with their camera.  
> Camera files: `.txt` (see [example](example/office/cameras/frame-000002.txt)); depth files: `.png` or `.npy`.

---

## 🏋 Training

### Prepare Datasets

Follow [CUT3R preprocessing](https://github.com/CUT3R/CUT3R/blob/main/docs/preprocess.md). Each scene requires RGB, depth, extrinsics, and intrinsics; sky masks are optional.

Scene layout (using `dl3dv` as example — see [`vpggt/datasets/dl3dv.py`](vpggt/datasets/dl3dv.py)):

```
dl3dv/1K/<scene_id>/dense/
├── cam/           # camera params (extrinsics + intrinsics), frame_xxxxx.npz
├── depth/         # depth maps, frame_xxxxx.npz
├── outlier_mask/  # invalid depth regions, frame_xxxxx.png
├── rgb/           # RGB frames, frame_xxxxx.png
└── sky_mask/      # sky segmentation, frame_xxxxx.png
```

**First run** (build cache, `use_cache=False`):
```bash
python vpggt/datasets/dl3dv.py
```

Key dataset config fields:

| Field | Purpose |
|---|---|
| `dataset_location` | Path to raw dataset |
| `use_cache` | `False` first run; `True` for training |
| `top_k` | Nearest-camera sampling range per scene |
| `z_far` | Max depth; pixels beyond are masked |
| `quick` | Fast preview (first N scenes only) |

### Training Config

Key fields in `configs/train.py`:

| Field | Default | Description |
|---|---|---|
| `output_dir` | `"outputs"` | Checkpoint & log root |
| `exp_name` | `"vpggt"` | Run identifier |
| `mixed_precision` | `"bf16"` | `"no"` / `"fp16"` / `"bf16"` |
| `model_url` | VGGT-1B | Pretrained backbone URL |
| `cam_drop_prob` | `0.1` | Camera prior dropout |
| `depth_drop_prob` | `0.3` | Depth prior dropout |
| `train_batch_images` | `24` | Images per batch |
| `checkpointing_steps` | `10000` | Save frequency |
| `wandb` | `False` | Enable W&B logging |

### Launch

```bash
# Single GPU
python train_vpggt.py --config configs/train.py

# Multi-GPU (8×)
accelerate launch --num_processes=8 train_vpggt.py --config configs/train.py
```

---

## 🤝 Citation

```bibtex
@article{vpggt2025,
  title   = {Deep Prior Learning for Embodied Scene Reconstruction and Tracking},
  author  = {Yimou Wu, Jiaxin Guo, Yun-hui Liu, Zheng Li},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgments

- [VGGT](https://github.com/facebookresearch/vggt) — Visual Geometry Grounded Transformer (Meta AI)
- [OmniVGGT](https://github.com/Livioni/OmniVGGT-official) — Omni-modality extension of VGGT
- [CUT3R](https://github.com/CUT3R/CUT3R) — Training pipeline and dataset preprocessing
- [viser](https://github.com/nerfstudio-project/viser) — 3D visualization server