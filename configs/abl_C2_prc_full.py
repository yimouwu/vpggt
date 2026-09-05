# ══ C2: PRC on top of OmniVGGT injection, FULL training (backbone unfrozen, all heads).
#    The main hypothesis: the anchor + a backbone that learns to encode prior
#    presence/consistency under the noisy formulation.
#    Pre-registered: imu >= 79 AND gt >= 92 AND V2-none in 54.4 +/- 1.
#    launch: bash vpggt/scripts/run_abl.sh C2
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C2-prc-full"
use_prior_init = True