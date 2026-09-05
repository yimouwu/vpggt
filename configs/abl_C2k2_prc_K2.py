# ══ C2-K2 (optional): PRC full training with K=2 (one gauge pass + ONE correction
#    = an EKF step from the prior mean). Run only after the eval-side K sweep.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C2k2-prc-K2"
use_prior_init = True; camera_iterations = 2