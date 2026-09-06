#!/usr/bin/env python3
"""VPGGT training (v3.4). OmniVGGT's recipe with: Accelerate gradient accumulation (accumulate()), all-rank
save_state + explicit train_state.json for resume, per-step seeded prior-dropout RNG (identical mask streams
for C0/C1/C2), fail-closed weight loading, realized prior-mixture logging. Metric scale is Stage 2 (not here)."""
import os, gc, json, math, subprocess, time
from collections import defaultdict

import numpy as np
import torch
import wandb
import accelerate
from tqdm import tqdm
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed, DistributedDataParallelKwargs

from vpggt.utils.configs import parse_configs
from vpggt.datasets.utils.misc import merge_dicts
from vpggt.utils.normalization import normalize_camera_extrinsics_and_points_batch
from train_utils import (build_dataset, build_cosine_warmup_scheduler, setup_logging, setup_directories,
                         setup_wandb, setup_tensorboard, load_model, build_optimizer, build_loss_criterion)

logger = get_logger(__name__, log_level="INFO")


def save_checkpoint(accelerator, save_dir, name, state):
    """ALL ranks call save_state (it writes per-rank RNG files); main adds the explicit progress record."""
    path = os.path.join(save_dir, name)
    accelerator.wait_for_everyone()
    accelerator.save_state(path)
    if accelerator.is_main_process:
        with open(os.path.join(path, "train_state.json"), "w") as f:
            json.dump(state, f, indent=2)
    accelerator.wait_for_everyone()
    logger.info(f"checkpoint -> {path}  {state}")


if __name__ == "__main__":
    cfg = parse_configs()
    save_dir, logging_dir = setup_directories(cfg)
    A = int(cfg.get("gradient_accumulation_steps", 1))
    accelerator = accelerate.Accelerator(
        mixed_precision=cfg.get("mixed_precision", "no"),
        project_config=ProjectConfiguration(project_dir=save_dir, logging_dir=logging_dir),
        gradient_accumulation_steps=A,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True, gradient_as_bucket_view=False)],
    )                                                    # [v3.4] no log_with / accelerator.log: one owner per log sink
    setup_logging(accelerator)
    seed = int(cfg.get("seed", 42)); set_seed(seed)
    rank, world = accelerator.process_index, accelerator.num_processes
    K = int(cfg.get("camera_iterations", 4)); assert K >= 1, "camera_iterations must be a positive integer"
    max_steps = cfg.get("max_steps", None)

    run = writer = None
    if accelerator.is_main_process:
        run = setup_wandb(cfg, save_dir); writer = setup_tensorboard(cfg, save_dir)

    model, base_sha = load_model(cfg, accelerator.device)
    train_dataloader, raw_sampler, raw_dataset = build_dataset(
        cfg.train_dataset, cfg.get("train_batch_images", 24), cfg.get("num_workers", 8),
        require_noisy=float(cfg.get("prior_clean_prob", 0.2)) < 1.0)
    n_before = len(train_dataloader)
    optimizer = build_optimizer(model, cfg)
    train_criterion = build_loss_criterion(cfg)
    model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, train_dataloader)
    n_local = len(train_dataloader)
    steps_per_epoch = math.ceil(n_local / A)             # Accelerate syncs the trailing partial group at end-of-dataloader
    num_epochs = int(cfg.get("num_train_epochs")); total_steps = num_epochs * steps_per_epoch
    logger.info(f"[data] microbatches: before prepare={n_before}, after prepare={n_local}, world={world}, accum={A} "
                f"-> steps/epoch={steps_per_epoch}, total={total_steps}. Double sharding iff after ~= before/world.")
    lr_scheduler = build_cosine_warmup_scheduler(optimizer, cfg.get("warmup_steps", 500), total_steps, cfg.get("eta_min_factor", 0.1))
    accelerator.register_for_checkpointing(lr_scheduler)

    # ── resume from the explicit record (never parsed from directory names)
    initial_epoch, resume_mb, global_step, resumed_from = 0, 0, 0, None
    rp = cfg.get("resume_model_path")
    if rp:
        st_file = os.path.join(rp, "train_state.json")
        if not os.path.isfile(st_file):
            raise FileNotFoundError(f"{rp}: train_state.json missing (fail-closed resume)")
        accelerator.load_state(rp); st = json.load(open(st_file))
        initial_epoch, resume_mb, global_step, resumed_from = st["epoch"], st["microbatch_in_epoch"], st["global_step"], rp
        logger.info(f"resumed {rp}: epoch={initial_epoch} microbatch={resume_mb} step={global_step}")

    agg = accelerator.unwrap_model(model).aggregator
    S_cfg = None
    meta_path = os.path.join(save_dir, "vpggt_meta.json")
    def write_meta(extra):
        if not accelerator.is_main_process: return
        try: git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        except Exception: git = "nogit"
        meta = {"exp_name": cfg.get("exp_name"), "protocol": "v3.4", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git,
                "base_ckpt": cfg.get("model_path"), "base_sha8": base_sha, "resumed_from": resumed_from,
                "flags": {k: cfg.get(k, None) for k in ("use_prior_init", "camera_iterations", "enable_depth", "enable_point", "prior_clean_prob")},
                "hparams": {k: cfg.get(k, None) for k in ("num_train_epochs", "train_batch_images", "gradient_accumulation_steps", "lr",
                            "lr_camera_head", "warmup_steps", "cam_drop_prob", "depth_drop_prob", "seed", "mixed_precision", "max_steps")},
                "data": {"microbatches_before_prepare": n_before, "microbatches_after_prepare": n_local, "world_size": world,
                         "steps_per_epoch": steps_per_epoch, "total_steps": total_steps},
                "train_dataset": cfg.get("train_dataset", "")}
        meta.update(extra)
        with open(meta_path, "w") as f: json.dump(meta, f, indent=2, default=str)
    write_meta({})

    for epoch in range(initial_epoch, num_epochs):
        model.train()
        for obj in (raw_dataset, raw_sampler):           # reach the REAL sampler/dataset (the prepared loader may hide them)
            if hasattr(obj, "set_epoch"): obj.set_epoch(epoch)
        skip = resume_mb if epoch == initial_epoch else 0
        loader = accelerator.skip_first_batches(train_dataloader, skip) if skip > 0 else train_dataloader
        progress = tqdm(total=steps_per_epoch, initial=skip // A, desc=f"Epoch {epoch + 1}/{num_epochs}", disable=not accelerator.is_local_main_process)
        group, group_n, t_log, imgs_since = defaultdict(float), 0, time.time(), 0
        stop = False

        for mb, batch in enumerate(loader, start=skip):
            agg.prior_rng = np.random.default_rng([seed, rank, epoch, mb])      # [v3.4] stateless -> reproducible & resumable
            batch = merge_dicts(batch)
            if S_cfg is None:
                S_cfg = tuple(batch["images"].shape)
                logger.info(f"[data] batch shapes: images={S_cfg} extrinsic={tuple(batch['extrinsic'].shape)} "
                            f"prior_present={'extrinsic_prior' in batch} depth={tuple(batch['depth'].shape)}")
                write_meta({"batch_images_shape": list(S_cfg)})
            new_extrinsics, _, new_world_points, new_depths = normalize_camera_extrinsics_and_points_batch(
                extrinsics=batch['extrinsic'], cam_points=None, world_points=batch['world_points'],
                depths=batch['depth'], point_masks=batch['valid_mask'])
            inputs = {'images': batch['images'], 'extrinsics': batch.get('extrinsic_prior', batch['extrinsic']).clone(),
                      'intrinsics': batch['intrinsic'], 'depth': batch['depth'].clone(), 'mask': batch['valid_mask'].clone()}
            batch['extrinsic'], batch['world_points'], batch['depth'] = new_extrinsics, new_world_points, new_depths

            with accelerator.accumulate(model):
                predictions = model(**inputs, num_iterations=K)
                with torch.amp.autocast('cuda', enabled=False):
                    loss_dict = train_criterion(predictions, batch)
                accelerator.backward(loss_dict['objective'])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), cfg.get('max_grad_norm', 1.0))
                optimizer.step(); optimizer.zero_grad()          # no-ops on non-sync microbatches (AcceleratedOptimizer)

            for k_, v_ in loss_dict.items():
                group[k_] += float(v_.detach()) if isinstance(v_, torch.Tensor) else float(v_)
            group_n += 1; imgs_since += int(batch['images'].shape[0] * batch['images'].shape[1])

            if accelerator.sync_gradients:
                lr_scheduler.step(); global_step += 1; progress.update(1)
                logs = {k_: v_ / group_n for k_, v_ in group.items()}; group.clear(); group_n = 0
                progress.set_postfix({k_: f"{v_:.4f}" for k_, v_ in logs.items() if k_ in ("objective", "loss_T", "loss_R")})
                if global_step % cfg.get("num_save_log", 20) == 0:
                    st = agg.prior_stats; c = max(st["calls"], 1)
                    logs.update({"prior/cam_empty_frac": st["cam_empty"] / c, "prior/cam_coverage": st["cam_frames"] / max(st["S"], 1),
                                 "prior/dep_empty_frac": st["dep_empty"] / c, "prior/dep_coverage": st["dep_frames"] / max(st["S"], 1),
                                 "sys/img_per_s": imgs_since * world / max(time.time() - t_log, 1e-6),
                                 "sys/peak_mem_GB": torch.cuda.max_memory_allocated() / 2 ** 30, "epoch": epoch})
                    for i, pg in enumerate(optimizer.param_groups): logs[f"lr/{pg.get('name', i)}"] = pg["lr"]
                    t_log, imgs_since = time.time(), 0
                    if accelerator.is_main_process:
                        if run is not None: wandb.log(logs, step=global_step)
                        if writer is not None:
                            for k_, v_ in logs.items(): writer.add_scalar(k_ if "/" in k_ else f"train/{k_}", v_, global_step)
                if global_step % cfg.get("checkpointing_steps", 5000) == 0:
                    save_checkpoint(accelerator, save_dir, f"checkpoint-{global_step}",
                                    {"epoch": epoch, "microbatch_in_epoch": mb + 1, "global_step": global_step})
                if max_steps and global_step >= int(max_steps):
                    stop = True; break
        progress.close()
        if stop:
            logger.info(f"max_steps={max_steps} reached (smoke run); no epoch checkpoint written"); break
        if cfg.get("save_each_epoch", True):
            save_checkpoint(accelerator, save_dir, f"checkpoint-epoch-{epoch + 1}",
                            {"epoch": epoch + 1, "microbatch_in_epoch": 0, "global_step": global_step})
        gc.collect(); torch.cuda.empty_cache()

    if accelerator.is_main_process:
        st = agg.prior_stats; c = max(st["calls"], 1)
        write_meta({"realized_prior_mixture": {"cam_empty_frac": st["cam_empty"] / c, "cam_coverage": st["cam_frames"] / max(st["S"], 1),
                                               "dep_empty_frac": st["dep_empty"] / c}, "final_step": global_step})
        if run is not None: wandb.finish()
        if writer is not None: writer.close()
    logger.info("All done!")