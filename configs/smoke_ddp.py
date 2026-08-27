exec(open("configs/smoke_gate.py").read())          # inherit everything
exp_name = "smoke-ddp"
num_save_log = 1
checkpointing_steps = 3          # force a mid-run collective save, then keep training
gradient_accumulation_steps = 2  # exercise the accumulate/no_sync path
num_workers = 6