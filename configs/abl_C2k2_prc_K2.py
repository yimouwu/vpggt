# Optional Stage-1 follow-up: train PRC with K=2.
# Decide after inspecting IT0--IT3 from the trained C2 (K=4).
# K=2 means IT0 followed by one post-anchor residual update.
# Under the current camera-loss formula, stage-weight sums are
# 0.8 for K=2 and 0.544 for K=4; this is not a guaranteed 1.47x gradient change.
# Keep this experiment disabled until the K=4 comparison is established.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C2k2-prc-K2"
use_prior_init = True
camera_iterations = 2