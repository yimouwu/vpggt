exec(open("configs/train_full.py").read())
exp_name = "smoke-full-ddp"
num_train_epochs = 1; num_save_log = 2; checkpointing_steps = 4; save_each_epoch = True
train_dataset = f"120 @ TarTanAirV1(dataset_location='datasets/processed/tartanair', annotation_dir='datasets/annotations/tartanair_v1', use_cache=True, top_k=64, z_far=1000, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985) \
 + 40 @ Vkitti2(dataset_location='datasets/processed/processed_vkitti', annotation_dir='datasets/annotations/vkitti2_train', use_cache=True, top_k=64, z_far=655, aug_crop=16, resolution={resolution}, transform=ColorJitter, seed=985)"