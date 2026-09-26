import os

exec(open("configs/_abl_common.py").read())

# C2 weights -> PRC + optional-prior-conditioned global scale token.
model_path = os.environ.get(
    "C2_CKPT",
    "outputs/abl-C2-prc-full-g3-b24a4-alloc1/"
    "checkpoint-epoch-2/model.safetensors",
)
resume_model_path = os.environ.get("VPGGT_SCALE_RESUME") or None

use_prior_init = True
enable_scale = True

allowed_missing_prefixes = (
    "aggregator.scale_encoder.",
    "scale_head.",
)

# Four GPUs: 4 * 24 * 3 = 288 nominal image slots per update.
train_batch_images = 24
gradient_accumulation_steps = 3
num_train_epochs = 2
max_steps = None

# Use the learning rates selected for this experiment.
lr = 1e-5
lr_patch_embed = 5e-6
lr_camera_head = 1e-5
lr_depth_head = 1e-5
lr_point_head = 1e-5
lr_scale = 2e-5

warmup_steps = 500
eta_min_factor = 0.1

scale_loss_weight = 1.0
scale_min_depth_pixels = 100

# Dataset contract: depth and translation are already expressed in meters.
metric_unit = "m"
metric_gt_is_metric = True
pose_prior_is_metric = True
depth_prior_is_metric = True

exp_name = "vpggt-prc-scale-tail-g4-b24a3"
_tag = os.environ.get("VPGGT_SCALE_TAG", "").strip()
if _tag:
    exp_name = f"{exp_name}-{_tag}"