# ══════════════════════════════════════════════════════════════════════
# VPGGT Probe (b): DENSE ADAPTIVE INJECTION (representation-space).
# Frozen backbone + frozen camera head; ONLY the 23 new injection groups
# train, so the prior is re-supplied before all 48 attention layers.
# Question: does saturating the representation-space injection schedule
# close the remaining translation gap on its own?
# ══════════════════════════════════════════════════════════════════════
output_dir = "outputs"
exp_name = "probe-dense-adaptive-injection"
logging_dir = "logs"

wandb = False
tensorboard = True
report_to = "tensorboard"
num_save_log = 10
num_save_visual = 500
checkpointing_steps = 1000

model_path = "checkpoints/OmniVGGT.safetensors"
model_url = "https://huggingface.co/Livioni/OmniVGGT/blob/main/OmniVGGT.safetensors"
model_load_strict = False
model_requires_grad = True
enable_camera = True
enable_point = False
enable_depth = False

use_prior_init = False
use_global_inject = True
aggregator_freeze = True
unfreeze_global_inject = True
camera_head_freeze=True

mixed_precision = "bf16"
seed = 42
num_train_epochs = 2
gradient_accumulation_steps = 1
max_grad_norm = 1.0
cam_drop_prob = 0.1
depth_drop_prob = 1.0
save_each_epoch = True

train_batch_images = 24
num_workers = 8

optimizer_type = "adamw"
adam_beta1 = 0.9
adam_beta2 = 0.95
adam_epsilon = 1e-8
adam_weight_decay = 0.01
lr = 2e-5
lr_camera_head = 2e-5
lr_scheduler_type = "cosine_with_warmup"
warmup_steps = 10
eta_min_factor = 0.1
camera_loss_weight = 5.0
camera_loss_type = "l1"
save_glb_visualization = False
resume_model_path = None

resolution = [(518, 518), (518, 490), (518, 462),
              (518, 434), (518, 406), (518, 378),
              (518, 350), (518, 336), (518, 322),
              (518, 294), (518, 266), (518, 252),
              (518, 238), (518, 210), (518, 182),
              (518, 168)]

train_dataset = f"6_000 @ TarTanAirV1(dataset_location='datasets/processed/tartanair', annotation_dir='datasets/annotations/tartanair_v1', use_cache=True, top_k=64, z_far=1000, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 2_000 @ Vkitti2(dataset_location='datasets/processed/processed_vkitti', annotation_dir='datasets/annotations/vkitti2_train', use_cache=True, top_k=64, z_far=655, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 1_000 @ TumRGBD(dataset_location='datasets/processed/tum', annotation_dir='datasets/annotations/tum_train', use_cache=True, top_k=64, z_far=10, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 1_000 @ C3VD(dataset_location='datasets/processed/c3vd', annotation_dir='datasets/annotations/c3vd_train', use_cache=True, top_k=64, z_far=0.15, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"