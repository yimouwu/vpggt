# ══ S: metric-scale readout head trained POST HOC on the winner's frozen weights.   # [v3.1+]
#    Everything frozen except scale_head (detached input -> forward-only backbone).
#    Target: log(alpha*), alpha* = metres per model-gauge unit (train_vpggt.py hunk C).
#    Set model_path to the winning candidate. launch: bash vpggt/scripts/run_abl.sh S
exec(open("configs/_abl_common.py").read())
exp_name = "abl-S-scale-readout"
model_path = "outputs/abl-C2-prc-full/checkpoint-epoch-2/model.safetensors"   # <- the winner
use_prior_init = True
enable_scale = True; scale_loss_weight = 1.0
aggregator_freeze = True; camera_head_freeze = True; depth_head_freeze = True; point_head_freeze = True
enable_checkpoint = False
num_train_epochs = 1; lr = 1e-4; lr_scale_head = 1e-4; warmup_steps = 200