# configs/train_full_v3.py — PRC trained operator, Stage-A (head-only).
# Verdict-driven recipe: A4 eliminated (use_global_inject=False); trust
# module NOT included until A3++ wins on V2; backbone frozen (Stage-B
# unfreeze is a separate, gated decision).
output_dir = "outputs"; exp_name = "vpggt-prc-xl"; logging_dir = "logs"
wandb = False; tensorboard = True; report_to = "tensorboard"
num_save_log = 20; num_save_visual = 500000; checkpointing_steps = 5000

model_path = "checkpoints/OmniVGGT.safetensors"
model_load_strict = False; model_requires_grad = True
enable_camera = True; enable_point = False; enable_depth = False  # depth head frozen anyway under aggregator_freeze; eval overlays base depth head

use_prior_init = True
use_global_inject = False          # ADR-62
anchor_gate = 1.0; gate_trainable = False
use_innov_cond = False; use_innov_gate = False   # flip ONLY if A3++ wins
aggregator_freeze = True; enable_checkpoint = False

mixed_precision = "bf16"; seed = 42
num_train_epochs = 2; gradient_accumulation_steps = 1
max_grad_norm = 1.0; cam_drop_prob = 0.1; depth_drop_prob = 1.0
save_each_epoch = True
train_batch_images = 24; num_workers = 8

optimizer_type = "adamw"; adam_beta1 = 0.9; adam_beta2 = 0.95
adam_epsilon = 1e-8; adam_weight_decay = 0.01
lr = 2e-5; lr_camera_head = 2e-5
lr_scheduler_type = "cosine_with_warmup"; warmup_steps = 1000; eta_min_factor = 0.1
camera_loss_weight = 5.0; camera_loss_type = "l1"
save_glb_visualization = False; resume_model_path = None

resolution = [(518, 518), (518, 490), (518, 462), (518, 434), (518, 406), (518, 378),
              (518, 350), (518, 336), (518, 322), (518, 294), (518, 266), (518, 252),
              (518, 238), (518, 210), (518, 182), (518, 168)]

train_dataset = f"40_000 @ TarTanAirV1(dataset_location='datasets/processed/tartanair', annotation_dir='datasets/annotations/tartanair_v1', use_cache=True, top_k=64, z_far=1000, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 8_000 @ Vkitti2(dataset_location='datasets/processed/processed_vkitti', annotation_dir='datasets/annotations/vkitti2_train', use_cache=True, top_k=64, z_far=655, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ TumRGBD(dataset_location='datasets/processed/tum', annotation_dir='datasets/annotations/tum_train', use_cache=True, top_k=64, z_far=10, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 4_000 @ C3VD(dataset_location='datasets/processed/c3vd', annotation_dir='datasets/annotations/c3vd_train', use_cache=True, top_k=64, z_far=0.15, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"