exec(open("configs/abl_scale.py").read())

# Same model, C2 initialization and peak learning rates as the formal run.
exp_name = f"{exp_name}-smoke"

# Smoke always starts from C2 weights, not from a saved SCALE training state.
resume_model_path = None

num_train_epochs = 1
max_steps = None
warmup_steps = 5

num_save_log = 5
num_save_visual = 500
checkpointing_steps = 100

# TA/TA_ANN, VK/VK_ANN, TU/TU_ANN, C3/C3_ANN,
# resolution and _common are inherited from _abl_common.py.
#
# Small logical sampling budgets; aligned to 4 GPUs * accumulation 3.
train_samples = {
    "tartanair_v1": 84,
    "vkitti2": 84,
    "tum": 84,
    "c3vd": 84,
}

# Rebuild this string after changing train_samples.
train_dataset = (
    f"{train_samples['tartanair_v1']:_} @ "
    f"TarTanAirV1(dataset_location='{TA}', annotation_dir='{TA_ANN}', "
    f"z_far=1000, {_common})"

    f" + {train_samples['vkitti2']:_} @ "
    f"Vkitti2(dataset_location='{VK}', annotation_dir='{VK_ANN}', "
    f"z_far=655, {_common})"

    f" + {train_samples['tum']:_} @ "
    f"TumRGBD(dataset_location='{TU}', annotation_dir='{TU_ANN}', "
    f"z_far=10, {_common})"

    f" + {train_samples['c3vd']:_} @ "
    f"C3VD(dataset_location='{C3}', annotation_dir='{C3_ANN}', "
    f"z_far=0.15, {_common})"
)