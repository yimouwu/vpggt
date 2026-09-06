# ══ C0: training-distribution CONTROL. Same recipe/data/budget as C1/C2; every training pose prior is clean GT
#    (prior_clean_prob=1.0; model-side dropout unchanged). Without C0, "released OmniVGGT -> C1" confounds the noisy
#    formulation with new domains and extra training. Run after C1/C2 if budget allows; if not run, narrow the claim.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C0-clean-control"
prior_clean_prob = 1.0
train_dataset = train_dataset.replace("prior_clean_prob=0.2", "prior_clean_prob=1.0")