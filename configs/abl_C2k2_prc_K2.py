# ══ C2-K2 (optional; NOT a clean control): PRC trained with K=2. Two confounds w.r.t. C2: (i) the camera loss averages
#    gamma^(K-1-k) over stages -> total stage weight 0.8 (K=2) vs 0.544 (K=4), i.e. x1.47 effective camera loss;
#    (ii) less head compute per step. K=1 would return iteration 0 only (PRC never reaches the output).
#    Run only if the eval-side K sweep on C2 shows IT1/IT2 >= IT3 consistently across prior conditions.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C2k2-prc-K2"
use_prior_init = True; camera_iterations = 2