# ══ Shared recipe for ALL Architecture-Ablation Candidates. A candidate config is this
#    file + a <=6-line diff, so every comparison is controlled by design.
#    Candidates this round (main): C1 = OmniVGGT + Noisy Prior Formulation; C2 = + PRC.
#    Optional (flags kept, not run by default): C4 (token injection off), C3 (dense
#    injection), C2k2 (K=2), S (metric-scale readout on the winner, post hoc).
#    Data: 4 platform domains, TRAIN split only (run vpggt/scripts/make_splits.sh first;
#    until then point the roots at the full trees and treat in-domain numbers as T-seen).
#    Pose prior = offline noisy dead reckoning v1-4, one version per window,
#    prior_clean_prob=0.2 clean windows; depth prior = GT (idealized, paper scope).
#    TartanAir-V2 is never trained on.
#    Launch (2xH800, NVLink):
#      accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
#        train_vpggt.py --config configs/<candidate>.py
output_dir = "outputs"; logging_dir = "logs"
wandb = False; tensorboard = True; report_to = "tensorboard"
num_save_log = 20; num_save_visual = 500000; checkpointing_steps = 5000

model_path = "checkpoints/OmniVGGT.safetensors"
model_load_strict = False; model_requires_grad = True
enable_camera = True; enable_depth = True; enable_point = True   # all heads, as OmniVGGT (required when the backbone trains)
enable_checkpoint = True                                           # activation checkpointing (OmniVGGT default)

# ── ablation axes (defaults = OmniVGGT) ──
use_prior_init = False          # PRC: output-space anchor
inject_camera_prior = True      # OmniVGGT per-layer token injection (False = optional C4 diagnostic)
use_global_inject = False       # dense injection (optional C3)
camera_iterations = 4           # K
enable_scale = False            # Stage S: metric-scale readout head (detached; trained post hoc)   # [v3.1+]
aggregator_freeze = False; unfreeze_global_inject = False; camera_head_freeze = False

mixed_precision = "bf16"; seed = 42
num_train_epochs = 2; gradient_accumulation_steps = 4              # 2 GPU x 24 img x 4 = 192 img/step
max_grad_norm = 1.0; cam_drop_prob = 0.1; depth_drop_prob = 0.3
save_each_epoch = True
train_batch_images = 24; num_workers = 8

optimizer_type = "adamw"; adam_beta1 = 0.9; adam_beta2 = 0.95; adam_epsilon = 1e-8; adam_weight_decay = 0.01
lr = 2e-5; lr_patch_embed = 1e-5; lr_camera_head = 2e-5; lr_depth_head = 2e-5; lr_point_head = 2e-5
lr_scheduler_type = "cosine_with_warmup"; warmup_steps = 500; eta_min_factor = 0.1
camera_loss_weight = 5.0; camera_loss_type = "l1"
depth_loss_weight = 1.0; depth_gradient_loss_fn = "grad"; depth_valid_range = 0.98
point_loss_weight = 1.0; point_gradient_loss_fn = "normal"; point_valid_range = 0.98
scale_loss_weight = 1.0                                                                             # [v3.1+ S]
save_glb_visualization = False; resume_model_path = None

resolution = [(518, 518), (518, 490), (518, 462), (518, 434), (518, 406), (518, 378),
              (518, 350), (518, 336), (518, 322), (518, 294), (518, 266), (518, 252),
              (518, 238), (518, 210), (518, 182), (518, 168)]

TA, TA_ANN = "datasets/splits/tartanair_v1_train", "datasets/annotations/tartanair_v1_train"
VK, VK_ANN = "datasets/splits/vkitti2_train",      "datasets/annotations/vkitti2_train"
TU, TU_ANN = "datasets/splits/tum_train",          "datasets/annotations/tum_train"
C3, C3_ANN = "datasets/splits/c3vd_train",         "datasets/annotations/c3vd_train"
train_dataset = f"40_000 @ TarTanAirV1(dataset_location='{TA}', annotation_dir='{TA_ANN}', use_cache=True, top_k=64, z_far=1000, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 8_000 @ Vkitti2(dataset_location='{VK}', annotation_dir='{VK_ANN}', use_cache=True, top_k=64, z_far=655, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ TumRGBD(dataset_location='{TU}', annotation_dir='{TU_ANN}', use_cache=True, top_k=64, z_far=10, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ C3VD(dataset_location='{C3}', annotation_dir='{C3_ANN}', use_cache=True, top_k=64, z_far=0.15, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"