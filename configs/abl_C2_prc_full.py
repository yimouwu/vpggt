# ======================================================
# C2: Noisy-Prior Training with PRC
# ======================================================

exec(open("configs/_abl_common.py").read())

# == Experiment Configuration ==
exp_name = "abl-C2-prc-full"

# == Architecture Configuration ==
use_prior_init = True