# ══ Shared recipe for ALL Stage-1 candidates (a candidate = this file + <=6 lines; comparisons are controlled by design).
#    C0 = same recipe, CLEAN training priors (training-distribution control)   C1 = + Noisy Prior Formulation   C2 = C1 + PRC
#    Stage 2 (metric scale: scale token + metric input channel) starts from the Stage-1 winner; it is NOT configured here.
#    Data: 4 platform domains, TRAIN split only. Pose prior = offline noisy dead reckoning v1-4 (one version per window),
#    clean-source probability prior_clean_prob; depth prior = GT (idealized). TartanAir-V2 is never trained on.
#    Launch: accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train_vpggt.py --config configs/<candidate>.py
output_dir = "outputs"; logging_dir = "logs"
wandb = True; wandb_entity = "vpggt"; wandb_project = "vpggt"; tensorboard = True
num_save_log = 20; checkpointing_steps = 5000; save_each_epoch = True; max_steps = None

model_path = "checkpoints/OmniVGGT.safetensors"        # fail-closed: must exist; keys outside the whitelists are errors
allowed_unexpected_prefixes = ("track_head.",); allowed_missing_prefixes = ()
model_requires_grad = True
enable_camera = True; enable_depth = True; enable_point = True
enable_checkpoint = True

# ── Stage-1 axes (defaults = OmniVGGT) ──
use_prior_init = False          # PRC
camera_iterations = 4           # K, a forward-time argument of the camera head (train K; eval sweeps K)
prior_clean_prob = 0.2          # P(clean GT source) per window at the dataset; C0 sets 1.0

mixed_precision = "bf16"; seed = 42
num_train_epochs = 2; gradient_accumulation_steps = 4              # 2 GPU x 24 x 4 = 192 images / optimizer step
max_grad_norm = 1.0; cam_drop_prob = 0.1; depth_drop_prob = 0.3
train_batch_images = 24; num_workers = 8
optimizer_type = "adamw"; adam_beta1 = 0.9; adam_beta2 = 0.95; adam_epsilon = 1e-8; adam_weight_decay = 0.01
lr = 2e-5; lr_patch_embed = 1e-5; lr_camera_head = 2e-5; lr_depth_head = 2e-5; lr_point_head = 2e-5
warmup_steps = 500; eta_min_factor = 0.1
camera_loss_weight = 5.0; camera_loss_type = "l1"
depth_loss_weight = 1.0; depth_gradient_loss_fn = "grad"; depth_valid_range = 0.98
point_loss_weight = 1.0; point_gradient_loss_fn = "normal"; point_valid_range = 0.98
resume_model_path = None

resolution = [(518, 518), (518, 490), (518, 462), (518, 434), (518, 406), (518, 378), (518, 350), (518, 336),
              (518, 322), (518, 294), (518, 266), (518, 252), (518, 238), (518, 210), (518, 182), (518, 168)]
TA, TA_ANN = "datasets/splits/tartanair_v1_train", "datasets/annotations/tartanair_v1_train"
VK, VK_ANN = "datasets/splits/vkitti2_train",      "datasets/annotations/vkitti2_train"
TU, TU_ANN = "datasets/splits/tum_train",          "datasets/annotations/tum_train"
C3, C3_ANN = "datasets/splits/c3vd_train",         "datasets/annotations/c3vd_train"
_common = f"use_cache=True, top_k=64, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985, prior_clean_prob=0.2"
train_dataset = (f"40_000 @ TarTanAirV1(dataset_location='{TA}', annotation_dir='{TA_ANN}', z_far=1000, {_common})"
                 f" + 8_000 @ Vkitti2(dataset_location='{VK}', annotation_dir='{VK_ANN}', z_far=655, {_common})"
                 f" + 4_000 @ TumRGBD(dataset_location='{TU}', annotation_dir='{TU_ANN}', z_far=10, {_common})"
                 f" + 4_000 @ C3VD(dataset_location='{C3}', annotation_dir='{C3_ANN}', z_far=0.15, {_common})")