# ══ VPGGT full recipe v2: residual anchor (A1, v2 semantics) + dense
#    injection (A4); full-network training with discriminative LR;
#    zero/identity-init guarantees step-0 == released OmniVGGT bitwise.
#
#    ── DO NOT LAUNCH until ALL three gates pass ──
#    (1) E0/E3 read & archived;
#    (2) TUM noisy regen sealed (diagnose gate >= 60);
#    (3) [SEALED] train_full = the existing 4 domains. NO new training domain;
#        TartanAir-V2's five environments stay strictly held-out OOD.
#        The guard is the V2-none transfer-cost column (54.4 +/- 1), not a new dataset. ══
output_dir = "outputs"; exp_name = "vpggt-full-v2"; logging_dir = "logs"
wandb = False; tensorboard = True; report_to = "tensorboard"
num_save_log = 20; num_save_visual = 100000; checkpointing_steps = 2000

model_path = "checkpoints/OmniVGGT.safetensors"
model_load_strict = False; model_requires_grad = True
enable_camera = True; enable_point = False; enable_depth = True   # depth head on: protects the depth column

use_prior_init = True
use_global_inject = False
aggregator_freeze = False; patch_embed_freeze = True
camera_head_freeze = False
anchor_gate = 1.0; gate_trainable = False
use_innov_cond = False; use_innov_gate = False   # promote ONLY if the A3+ probe wins on V2

mixed_precision = "bf16"; seed = 42
num_train_epochs = 3
gradient_accumulation_steps = 1
max_grad_norm = 1.0; cam_drop_prob = 0.1; depth_drop_prob = 0.5
save_each_epoch = True
train_batch_images = 24; num_workers = 8

optimizer_type = "adamw"; adam_beta1 = 0.9; adam_beta2 = 0.95
adam_epsilon = 1e-8; adam_weight_decay = 0.01
lr = 2e-6                      # backbone crawls
lr_global_inject = 2e-5        # new zero-init groups learn fast
lr_camera_head = 1e-5; lr_depth_head = 5e-6
lr_scheduler_type = "cosine_with_warmup"
warmup_steps = 70             # per-process; 8 GPUs => ~2.4k items total warmup
eta_min_factor = 0.1
camera_loss_weight = 5.0; camera_loss_type = "l1"
depth_loss_weight = 1.0; depth_gradient_loss_fn = "grad"; depth_valid_range = 0.98
save_glb_visualization = False; resume_model_path = None

resolution = [(518, 518), (518, 490), (518, 462), (518, 434), (518, 406), (518, 378),
              (518, 350), (518, 336), (518, 322), (518, 294), (518, 266), (518, 252),
              (518, 238), (518, 210), (518, 182), (518, 168)]

train_dataset = f"40_000 @ TarTanAirV1(dataset_location='datasets/processed/tartanair', annotation_dir='datasets/annotations/tartanair_v1', use_cache=True, top_k=64, z_far=1000, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 8_000 @ Vkitti2(dataset_location='datasets/processed/processed_vkitti', annotation_dir='datasets/annotations/vkitti2_train', use_cache=True, top_k=64, z_far=655, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ TumRGBD(dataset_location='datasets/processed/tum', annotation_dir='datasets/annotations/tum_train', use_cache=True, top_k=64, z_far=10, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ C3VD(dataset_location='datasets/processed/c3vd', annotation_dir='datasets/annotations/c3vd_train', use_cache=True, top_k=64, z_far=0.15, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"
# ── APPEND >= 1 general domain BEFORE launching, e.g. (processor script to be
#    added once the raw dataset on disk is confirmed): ──
# + 20_000 @ ScannetppV2(dataset_location='datasets/processed/scannetppv2', annotation_dir='datasets/annotations/scannetppv2_train', use_cache=True, top_k=64, z_far=100, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)