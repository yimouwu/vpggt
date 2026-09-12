# ======================================================
# C1 Smoke Test
# ======================================================

# exec(open("configs/abl_C1_omnivggt_noisy.py").read())

# # == Experiment Configuration ==
# exp_name = "smoke-C1"

# # == Training Configuration ==
# max_steps = 30
# save_each_epoch = False
# save_final_checkpoint = False
# checkpointing_steps = 10 ** 9

# # == Logging Configuration ==
# wandb = False
# num_save_log = 5

# # == Visualization Configuration ==
# save_glb_visualization = True
# num_save_visual = 30

exec(open("configs/abl_C1_omnivggt_noisy.py", encoding="utf-8").read())

exp_name = "smoke-C1-upstream-r4"

max_steps = 30
resume_model_path = None

save_each_epoch = False
save_final_checkpoint = True
checkpointing_steps = 10 ** 9

wandb = False
num_save_log = 5

save_glb_visualization = False
save_visual_each_epoch = False