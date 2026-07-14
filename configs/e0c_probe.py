# ======================================================
# VPGGT E0-c Probe: output-space anchoring, clean GT prior
# Question: does anchoring the camera-head refinement at the
# sensed prior lift Sintel RTA@5 from 76.3 to 90+?
# ======================================================

# == Common Configuration ==
output_dir = "outputs"
exp_name = "e0c-probe"
logging_dir = "logs"

# == Logging Configuration ==
wandb = False
tensorboard = True
report_to = "tensorboard"
num_save_log = 10
num_save_visual = 500
checkpointing_steps = 1000

# == Model Configuration ==
model_path = "checkpoints/OmniVGGT.safetensors"   # official OmniVGGT weights (strict=False)
model_url = "https://huggingface.co/Livioni/OmniVGGT/blob/main/OmniVGGT.safetensors" # "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
model_load_strict = False
model_requires_grad = True
enable_camera = True
enable_point = False        # skip DPT heads: E0-c trains the camera head only
enable_depth = False

# == VPGGT Ablation Flags ==
use_prior_init = True       # (c): anchor the refinement chain at the prior
use_global_inject = False   # (b) off
aggregator_freeze = True    # head-only training; backbone stays official
unfreeze_global_inject = False

# == Training Configuration ==
mixed_precision = "bf16"
seed = 42
num_train_epochs = 2
gradient_accumulation_steps = 1
max_grad_norm = 1.0
cam_drop_prob = 0.1         # keep per-frame prior mixing (k ~ U[0,S] + 10% full drop)
depth_drop_prob = 1.0       # depth prior irrelevant here; always dropped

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
lr_camera_head = 2e-5

# == Learning Rate Scheduler Configuration ==
lr_scheduler_type = "cosine_with_warmup"
warmup_steps = 500
eta_min_factor = 0.1

# == Loss Configuration ==
camera_loss_weight = 5.0
camera_loss_type = "l1"

# == Visualization ==
save_glb_visualization = False

# == Resume Configuration ==
resume_model_path = None

# == Dataset Configuration ==
resolution = [(518, 518), (518, 490), (518, 462), 
              (518, 434), (518, 406), (518, 378), 
              (518, 350), (518, 336), (518, 322), 
              (518, 294), (518, 266), (518, 252), 
              (518, 238), (518, 210), (518, 182), 
              (518, 168)]

# Small probe recipe; swap in Co3d/TarTanAir when caches are ready.
train_dataset = f"1000 @ ARKitScenesHigh(use_cache = True, quick = False, top_k = 64, dset='Training', z_far = 50, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"