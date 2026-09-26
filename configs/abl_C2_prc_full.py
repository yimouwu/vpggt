# ======================================================
# C2: Noisy-Prior Training with PRC
# Three-GPU Stage-1 run
# ======================================================

exec(open("configs/_abl_common.py").read())

# == Experiment Configuration ==
exp_name = "abl-C2-prc-full-g3-b24a4-alloc1"

# == Architecture Configuration ==
use_prior_init = True