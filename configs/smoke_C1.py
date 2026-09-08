# ======================================================
# C1 Smoke Test
# ======================================================

exec(open("configs/abl_C1_omnivggt_noisy.py").read())

# == Experiment Configuration ==
exp_name = "smoke-C1"

# == Training Configuration ==
max_steps = 30
save_each_epoch = False
save_final_checkpoint = False
checkpointing_steps = 10 ** 9

# == Logging Configuration ==
wandb = False
num_save_log = 5

# == Visualization Configuration ==
save_glb_visualization = True
num_save_visual = 30