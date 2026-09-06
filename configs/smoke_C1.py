exec(open("configs/_abl_common.py").read())
exp_name = "smoke-C1"; use_prior_init = False                      
max_steps = 30; num_save_log = 5; save_each_epoch = False; checkpointing_steps = 10 ** 9; wandb = False