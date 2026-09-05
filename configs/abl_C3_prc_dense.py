# ══ C3 (optional): PRC + dense injection before all 48 attention layers (+~24M).
#    Expected: no gain / OOD loss at this data scale; reported as a scoped negative.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C3-prc-dense"
use_prior_init = True; use_global_inject = True