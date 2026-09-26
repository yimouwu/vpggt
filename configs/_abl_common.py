# ======================================================
# VPGGT Stage-1 Training Configuration
# ======================================================

# == Common Configuration ==
output_dir = "outputs"
exp_name = "vpggt-stage1"
logging_dir = "logs"

# == Logging Configuration ==
wandb = True
wandb_entity = "vpggt"
wandb_project = "vpggt"

tensorboard = True
report_to = "tensorboard"

num_save_log = 20
num_save_visual = 5000
checkpointing_steps = 5000

# == Model Configuration ==
model_path = "checkpoints/OmniVGGT.safetensors"
allowed_unexpected_prefixes = ("track_head.",)
allowed_missing_prefixes = ()

model_requires_grad = True
enable_point = True
enable_depth = True
enable_camera = True
enable_checkpoint = True

# == Architecture Configuration ==
use_prior_init = False

# Original camera-head refinement count.
# Normal evaluation uses the same value as training.
camera_iterations = 4

# == Training Configuration ==
mixed_precision = "bf16"
seed = 42
num_train_epochs = 2

gradient_accumulation_steps = 4
max_grad_norm = 1.0

cam_drop_prob = 0.1
depth_drop_prob = 0.3
prior_clean_prob = 0.2

save_each_epoch = True
save_final_checkpoint = True
max_steps = None

# == Dataset Configuration ==
train_batch_images = 24
num_workers = 8

# == Optimizer Configuration ==
optimizer_type = "adamw"
adam_beta1 = 0.9
adam_beta2 = 0.95
adam_epsilon = 1e-8
adam_weight_decay = 0.01

# == Learning Rate Configuration ==
lr = 2e-5
lr_patch_embed = 1e-5
lr_camera_head = 2e-5
lr_depth_head = 2e-5
lr_point_head = 2e-5

# == Learning Rate Scheduler Configuration ==
lr_scheduler_type = "cosine_with_warmup"
warmup_steps = 500
eta_min_factor = 0.1

# == Loss Configuration ==
# Camera loss
camera_loss_weight = 5.0
camera_loss_type = "l1"

# Depth loss
depth_loss_weight = 1.0
depth_gradient_loss_fn = "grad"
depth_valid_range = 0.98

# Point loss
point_loss_weight = 1.0
point_gradient_loss_fn = "normal"
point_valid_range = 0.98

# == Visualization Configuration ==
save_glb_visualization = True
save_visual_each_epoch = True

vis_conf_threshold = 0.2
vis_filter_by_frames = "All"
vis_mask_black_bg = False
vis_mask_white_bg = False
vis_show_cam = True
vis_mask_sky = False
vis_prediction_mode = "Predicted Depth"

# == Resume Configuration ==
resume_model_path = None

# == Dataset Configuration ==
resolution = [(518, 518), (518, 490), (518, 462),
              (518, 434), (518, 406), (518, 378),
              (518, 350), (518, 336), (518, 322),
              (518, 294), (518, 266), (518, 252),
              (518, 238), (518, 210), (518, 182),
              (518, 168)]

TA = "datasets/splits/tartanair_v1_train"
TA_ANN = "datasets/annotations/tartanair_v1_train"

VK = "datasets/splits/vkitti2_train"
VK_ANN = "datasets/annotations/vkitti2_train"

TU = "datasets/splits/tum_train"
TU_ANN = "datasets/annotations/tum_train"

C3 = "datasets/splits/c3vd_train"
C3_ANN = "datasets/annotations/c3vd_train"

# Logical sampling budgets, NOT upper bounds on raw frame indices.
#
# Three-GPU Stage-1 recipe:
#   95,004 logical samples / epoch
#   95,004 / 3 ranks / 4 accumulation = 7,917 updates / epoch
#
# Compared with the previous 95,000 budget:
#   TarTanAir receives +4 logical samples for full-update alignment.
train_samples = {
    "tartanair_v1": 70_004,
    "vkitti2": 13_000,
    "tum": 4_000,
    "c3vd": 8_000,
}

_common = (
    f"use_cache=True, top_k=64, aug_crop=16, resolution={resolution}, "
    f"transform=ColorJitter, seed=985, "
    f"prior_clean_prob={prior_clean_prob}, "
    "prior_noisy_versions=(1, 2, 3, 4), require_noisy_priors=True"
)

train_dataset = (
    f"{train_samples['tartanair_v1']:_} @ "
    f"TarTanAirV1(dataset_location='{TA}', annotation_dir='{TA_ANN}', "
    f"z_far=1000, {_common})"

    f" + {train_samples['vkitti2']:_} @ "
    f"Vkitti2(dataset_location='{VK}', annotation_dir='{VK_ANN}', "
    f"z_far=655, {_common})"

    f" + {train_samples['tum']:_} @ "
    f"TumRGBD(dataset_location='{TU}', annotation_dir='{TU_ANN}', "
    f"z_far=10, {_common})"

    f" + {train_samples['c3vd']:_} @ "
    f"C3VD(dataset_location='{C3}', annotation_dir='{C3_ANN}', "
    f"z_far=0.15, {_common})"
)