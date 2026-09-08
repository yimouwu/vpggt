# ======================================================
# C0: Clean-Prior Training Control
# ======================================================

exec(open("configs/_abl_common.py").read())

# == Experiment Configuration ==
exp_name = "abl-C0-clean-control"

# == Prior Configuration ==
prior_clean_prob = 1.0
train_dataset = train_dataset.replace(
    "prior_clean_prob=0.2",
    "prior_clean_prob=1.0"
)