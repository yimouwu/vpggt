# ══ C1: OmniVGGT architecture UNCHANGED + Noisy Prior Formulation, full training.
#    Answers: is the data/formulation contribution sufficient on its own?
#    Pre-registered (V2 10x3 final RTA@5): imu <= 76 keeps the mechanism claim;
#    imu >= 78.7 (prior line) demotes the central claim to "formulation-first".
#    Also watch: GT row (may drop below 92.5 if the head learns a constant distrust).
#    launch: bash vpggt/scripts/run_abl.sh C1
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C1-omnivggt-noisy"