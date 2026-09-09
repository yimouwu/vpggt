#!/usr/bin/env python3
"""VPGGT Training Script"""

import os
import gc
from pathlib import Path

import torch
import wandb
import accelerate
from tqdm import tqdm
import itertools

import json
import math
import shutil
import subprocess
import time
import numpy as np

from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed, DistributedDataParallelKwargs

from vpggt.utils.configs import parse_configs
from vpggt.datasets.utils.misc import merge_dicts
from vpggt.utils.misc import select_first_batch
from vpggt.utils.normalization import normalize_camera_extrinsics_and_points_batch
from visual_util import (
    predictions_to_glb,
    get_world_points_from_depth,
)
from train_utils import (
    build_dataset,
    build_cosine_warmup_scheduler,
    setup_logging,
    setup_directories,
    setup_wandb,
    setup_tensorboard,
    load_model,
    build_optimizer,
    build_loss_criterion,
)

logger = get_logger(__name__, log_level="INFO")


def save_checkpoint(accelerator, save_path, train_state, meta_path):
    """Save accelerator state on all ranks and explicit progress on the main rank."""
    accelerator.wait_for_everyone()
    accelerator.save_state(save_path)

    if accelerator.is_main_process:
        with open(os.path.join(save_path, "train_state.json"), "w") as f:
            json.dump(train_state, f, indent=2)

        shutil.copyfile(
            meta_path,
            os.path.join(save_path, "vpggt_meta.json"),
        )

    accelerator.wait_for_everyone()


if __name__ == '__main__':
    # ======================================================
    # 1. Configuration and Initialization
    # ======================================================
    # Parse configuration
    cfg = parse_configs()
    save_dir, logging_dir = setup_directories(cfg)
    
    accelerator_project_config = ProjectConfiguration(
        project_dir=save_dir,
        logging_dir=logging_dir
    )
    
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True,
        gradient_as_bucket_view=False,
    )

    accelerator = accelerate.Accelerator(
        mixed_precision=cfg.get("mixed_precision", "no"),  # Removed trailing space.
        log_with=None,  # [LOG] W&B and TensorBoard are managed explicitly below.
        project_config=accelerator_project_config,
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        kwargs_handlers=[ddp_kwargs],
    )
    
    setup_logging(accelerator)
    set_seed(cfg.get("seed", 42))
    logger.info(f"Random seed set to {cfg.get('seed', 42)}")

    # [K / LOG] begin
    camera_iterations = cfg.get("camera_iterations", 4)
    max_steps = cfg.get("max_steps", None)
    run = None
    # [K / LOG] end
    
    writer = None
    if accelerator.is_main_process:
        run = setup_wandb(cfg, save_dir)  # [LOG] Keep the run identifier for evaluation.
        writer = setup_tensorboard(cfg, save_dir)
    
    # Load model
    model, base_sha = load_model(cfg, accelerator.device)  # [LOG] Local checkpoint fingerprint.

    # ======================================================
    # 2. Dataset and DataLoader
    # ======================================================
    logger.info("Building datasets...")
    
    # Training dataset
    train_dataloader = build_dataset(
        dataset=cfg.train_dataset,
        batch_size=cfg.get("train_batch_images", 24),
        num_workers=cfg.get("num_workers", 8),
        test=False
    )

    # [FIX / LOG] begin
    raw_dataset = train_dataloader.dataset
    raw_sampler = train_dataloader.sampler
    batches_before_prepare = len(train_dataloader)
    logger.info(f"Training sampler: {type(raw_sampler).__name__}")
    # [FIX / LOG] end
    
    # ======================================================
    # 3. Optimizer and Loss
    # ======================================================
    
    # Build optimizer
    optimizer = build_optimizer(model, cfg)
    
    # Build loss criterion
    train_criterion = build_loss_criterion(cfg)
    
    # ======================================================
    # 4. Prepare for Distributed Training
    # ======================================================
    logger.info("Preparing model, optimizer, and dataloaders for distributed training...")
    
    # Prepare model, optimizer, and dataloader FIRST (WITHOUT scheduler)
    model, optimizer, train_dataloader = \
        accelerator.prepare(model, optimizer, train_dataloader)
    
    # NOW calculate training steps based on ACTUAL sharded dataloader
    # After prepare(), len(train_dataloader) returns the LOCAL length for this process
    world_size = accelerator.num_processes
    gradient_accumulation_steps = accelerator.gradient_accumulation_steps  # [FIX]
    actual_local_batches = len(train_dataloader)

    # [FIX] The final partial accumulation group also performs one update.
    if actual_local_batches == 0:
        raise RuntimeError("The prepared training dataloader is empty")
    local_steps_per_epoch = math.ceil(actual_local_batches / gradient_accumulation_steps)
    total_training_steps = cfg.get('num_train_epochs') * local_steps_per_epoch
    
    logger.info("Training steps calculation (AFTER Accelerate sharding):")
    logger.info(f"  World size: {world_size}")
    logger.info(f"  Actual local batches: {actual_local_batches}")
    logger.info(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    logger.info(f"  Steps per epoch (per process): {local_steps_per_epoch}")
    logger.info(f"  Total training steps: {total_training_steps}")
    logger.info(f"  Batches before prepare: {batches_before_prepare}")  # [LOG]
    
    lr_scheduler = build_cosine_warmup_scheduler(
        optimizer=optimizer,
        warmup_steps=cfg.get("warmup_steps", 5000),
        total_steps=total_training_steps,
        eta_min_factor=cfg.get("eta_min_factor", 0.1)
    )
    accelerator.register_for_checkpointing(lr_scheduler)
    
    # ======================================================
    # 5. Resume from Checkpoint (if specified)
    # ======================================================
    initial_step = 0
    initial_epoch = 0

    # progress is read from a file, not inferred from a directory name.
    initial_microbatch = 0
    resume_path = cfg.get("resume_model_path")

    if resume_path:
        state_path = os.path.join(resume_path, "train_state.json")
        if not os.path.isfile(state_path):
            raise FileNotFoundError(
                f"{resume_path}: train_state.json is missing. "
                "Use a checkpoint written by this training script."
            )

        with open(state_path, "r") as f:
            saved_state = json.load(f)

        expected = {
            "world_size": world_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "camera_iterations": camera_iterations,
            "use_prior_init": bool(cfg.get("use_prior_init", False)),
            "local_batches_per_epoch": actual_local_batches,
        }
        for key, value in expected.items():
            if saved_state.get(key) != value:
                raise ValueError(
                    f"Resume mismatch for {key}: "
                    f"checkpoint={saved_state.get(key)!r}, current={value!r}"
                )

        initial_epoch = saved_state["epoch"]
        initial_microbatch = saved_state["microbatch_in_epoch"]
        initial_step = saved_state["global_step"]

        if initial_microbatch == actual_local_batches:
            initial_epoch += 1
            initial_microbatch = 0

        if not 0 <= initial_microbatch < actual_local_batches:
            raise ValueError("Invalid microbatch position in train_state.json")
        if initial_microbatch % gradient_accumulation_steps != 0:
            raise ValueError("Resume must start at an optimizer-update boundary")

        logger.info(f"Resuming from checkpoint: {resume_path}")
        accelerator.load_state(resume_path)
        logger.info(
            f"Resumed at epoch {initial_epoch}, "
            f"microbatch {initial_microbatch}, step {initial_step}"
        )

    # [LOG] begin: metadata is written once and updated without dropping fields.
    try:
        git_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        git_revision = "nogit"

    meta_path = os.path.join(save_dir, "vpggt_meta.json")
    meta = {
        "exp_name": cfg.get("exp_name"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": git_revision,
        "recipe": "stage1-minimal-manual-accumulation",
        "base_ckpt": cfg.get("model_path"),
        "base_sha8": base_sha,
        "resumed_from": resume_path,
        "wandb_run_id": run.id if run is not None else None,
        "flags": {
            "use_prior_init": bool(cfg.get("use_prior_init", False)),
            "camera_iterations": camera_iterations,
            "enable_camera": cfg.get("enable_camera", True),
            "enable_depth": cfg.get("enable_depth", True),
            "enable_point": cfg.get("enable_point", True),
            "prc_gauge": "sum_anchored_norms",
        },
        "world_size": world_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "batches_before_prepare": batches_before_prepare,
        "local_batches_per_epoch": actual_local_batches,
        "steps_per_epoch": local_steps_per_epoch,
        "train_dataset": cfg.get("train_dataset"),
    }

    if accelerator.is_main_process:
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
    accelerator.wait_for_everyone()
    # [LOG] end
    
    # ======================================================
    # 6. Training Information
    # ======================================================
    logger.info("=" * 60)
    logger.info("Training Configuration Summary")
    logger.info("=" * 60)
    logger.info(f"  Number of epochs: {cfg.get('num_train_epochs')}")
    logger.info(f"  Examples per epoch (this process): {len(train_dataloader)}")
    logger.info(f"  Steps per epoch (this process): {local_steps_per_epoch}")
    logger.info(f"  Total training steps (this process): {total_training_steps}")
    logger.info("---")
    logger.info(f"  Batch size per device: {cfg.get('train_batch_images')}")
    logger.info(f"  Number of GPUs: {world_size}")
    logger.info(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    logger.info(f"  Effective global batch size: {cfg.get('train_batch_images') * world_size * gradient_accumulation_steps}")
    logger.info("---")
    logger.info(f"  Max gradient norm: {cfg.get('max_grad_norm', 1.0)}")
    logger.info(f"  Mixed precision: {cfg.get('mixed_precision', 'no')}")
    logger.info(f"  Checkpointing frequency: every {cfg.get('checkpointing_steps', 10000)} steps")
    logger.info(f"  Logging frequency: every {cfg.get('num_save_log', 10)} steps")
    logger.info(f"  Camera refinement iterations: {camera_iterations}")  # [K]
    logger.info("=" * 60)

    # ======================================================
    # 7. Training Loop
    # ======================================================
    global_step = initial_step
    accumulation_steps = gradient_accumulation_steps  # [FIX] One accumulation count.

    # [FIX / LOG] begin
    aggregator = accelerator.unwrap_model(model).aggregator
    optimizer.zero_grad()
    stop_training = False
    logged_batch_shape = False

    train_state = {
        "epoch": initial_epoch,
        "microbatch_in_epoch": initial_microbatch,
        "global_step": global_step,
        "world_size": world_size,
        "gradient_accumulation_steps": accumulation_steps,
        "camera_iterations": camera_iterations,
        "use_prior_init": bool(cfg.get("use_prior_init", False)),
        "local_batches_per_epoch": actual_local_batches,
    }
    # [FIX / LOG] end
    
    for epoch in range(initial_epoch, cfg.get('num_train_epochs')):
        if max_steps is not None and global_step >= max_steps:  # [LOG] Smoke-run limit.
            break

        logger.info("=" * 60)
        logger.info(f"Starting Epoch {epoch + 1}/{cfg.get('num_train_epochs')}")
        logger.info("=" * 60)
        
        model.train()
        
        # Set epoch for proper shuffling in distributed training
        # [FIX] Keep access to the original dataset and sampler after prepare().
        if hasattr(raw_dataset, 'set_epoch'):
            raw_dataset.set_epoch(epoch)
        if hasattr(raw_sampler, 'set_epoch'):
            raw_sampler.set_epoch(epoch)
        if hasattr(train_dataloader, 'set_epoch'):
            train_dataloader.set_epoch(epoch)
        
        # [FIX] Distinguish microbatch position from optimizer-step position.
        microbatch_start = initial_microbatch if epoch == initial_epoch else 0
        step_in_epoch = microbatch_start // accumulation_steps
        
        progress_bar = tqdm(
            total=local_steps_per_epoch,
            initial=step_in_epoch,
            desc=f"Epoch {epoch + 1}",
            disable=not accelerator.is_local_main_process,
        )
        
        # Build iterator so we can skip already completed batches when resuming
        if microbatch_start > 0:  # [FIX]
            logger.info(f"Skipping {microbatch_start} batches to resume within epoch {epoch + 1}")

        # [FIX] begin
        train_iter = (
            accelerator.skip_first_batches(train_dataloader, microbatch_start)
            if microbatch_start > 0 else train_dataloader
        )
        if hasattr(train_iter, 'set_epoch'):
            train_iter.set_epoch(epoch)

        images_since_log = 0
        time_last_log = time.time()
        # [FIX] end
        
        # Training loop for this epoch
        for step, batch in enumerate(train_iter, start=microbatch_start):  # [FIX]
            # [FIX] Seed only the existing prior-selection RNG.
            aggregator.prior_rng = np.random.default_rng([
                cfg.get("seed", 42),
                accelerator.process_index,
                epoch,
                step,
            ])

            batch = merge_dicts(batch)

            # [LOG] begin
            images_since_log += int(
                batch['images'].shape[0] * batch['images'].shape[1]
            )
            if not logged_batch_shape:
                logger.info(
                    f"[data] images={tuple(batch['images'].shape)} "
                    f"extrinsic={tuple(batch['extrinsic'].shape)} "
                    f"depth={tuple(batch['depth'].shape)} "
                    f"extrinsic_prior={'extrinsic_prior' in batch}",
                    main_process_only=False,
                )
                if accelerator.is_main_process:
                    meta["batch_images_shape"] = list(batch['images'].shape)
                    with open(meta_path, "w") as f:
                        json.dump(meta, f, indent=2, default=str)
                logged_batch_shape = True
            # [LOG] end
            
            # Normalize camera extrinsics and points for loss computation
            new_extrinsics, _, new_world_points, new_depths = normalize_camera_extrinsics_and_points_batch(
                extrinsics=batch['extrinsic'],
                cam_points=None,
                world_points=batch['world_points'],
                depths=batch['depth'],
                point_masks=batch['valid_mask'],
            )
            
            # Store original inputs for model
            input_extrinsics = batch['extrinsic_prior'].clone()
            input_depths = batch['depth'].clone()
            input_mask = batch['valid_mask'].clone()
            
            # Update batch with normalized values for loss computation
            batch['extrinsic'] = new_extrinsics
            batch['world_points'] = new_world_points
            batch['depth'] = new_depths
            
            # Forward pass
            inputs = {
                'images': batch['images'],
                'extrinsics': input_extrinsics,
                'intrinsics': batch['intrinsic'],
                'depth': input_depths,
                'mask': input_mask
            }
            predictions = model(**inputs, num_iterations=camera_iterations)  # [K]
            
            # Compute loss
            loss_details = {}
            with torch.amp.autocast('cuda', enabled=False):
                loss_dict = train_criterion(predictions, batch)
                for key, value in loss_dict.items():
                    if isinstance(value, torch.Tensor):
                        loss_details[key] = value.detach().item()
                    else:
                        loss_details[key] = value
            
            if not torch.isfinite(loss_dict['objective']).item():  # [FIX]
                raise FloatingPointError(
                    f"Non-finite objective: rank={accelerator.process_index}, "
                    f"epoch={epoch}, microbatch={step}"
                )
            # [FIX] Correct the last partial group; complete groups use factor 1.
            group_start = (step // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, actual_local_batches - group_start)
            accelerator.backward(
                loss_dict['objective'] * (accumulation_steps / group_size)
            )
            progress_bar.set_postfix(**loss_details)
            
            # Optimizer step with gradient accumulation
            # [FIX] Handle the epoch's final group in the same update block.
            last_batch = step + 1 == actual_local_batches
            if (step + 1) % accumulation_steps == 0 or last_batch:
                # accelerator.clip_grad_norm_(model.parameters(), cfg.get('max_grad_norm', 1.0))
                grad_norm = accelerator.clip_grad_norm_(
                    model.parameters(), cfg.get('max_grad_norm', 1.0)
                )
                if not torch.isfinite(grad_norm).item():  # [FIX]
                    raise FloatingPointError(
                        f"Non-finite gradient norm: rank={accelerator.process_index}, "
                        f"epoch={epoch}, microbatch={step}"
                    )
                
                # Optimizer step
                optimizer.step()
                optimizer.zero_grad()

                # [FIX] Do not advance the scheduler after a skipped update.
                if accelerator.optimizer_step_was_skipped:
                    logger.warning("Optimizer update skipped")
                    continue

                lr_scheduler.step()
                
                progress_bar.update(1)
                global_step += 1

                # [FIX] Save the actual next microbatch position.
                train_state.update({
                    "epoch": epoch,
                    "microbatch_in_epoch": step + 1,
                    "global_step": global_step,
                })

                # [LOG / VIS] begin
                log_due = (
                    global_step % cfg.get("num_save_log", 10) == 0
                    or last_batch
                )
                visual_due = cfg.get("save_glb_visualization", False) and (
                    global_step % cfg.get("num_save_visual", 5000) == 0
                    or (last_batch and cfg.get("save_visual_each_epoch", True))
                )
                # [LOG / VIS] end
                
                # Logging
                if accelerator.is_main_process and log_due:  # [LOG]
                    # [LOG] Keep the original last-microbatch loss convention.
                    elapsed = max(time.time() - time_last_log, 1e-6)
                    system_details = {
                        "sys/img_per_s_rank0": images_since_log / elapsed,
                        "sys/peak_mem_GB_rank0": (
                            torch.cuda.max_memory_allocated() / 2 ** 30
                            if torch.cuda.is_available() else 0.0
                        ),
                    }
                    logger.info(
                        f"Step {global_step}: {loss_details} | {system_details}"
                    )

                    if cfg.get("wandb", False):
                        wandb_dict = {**loss_details, **system_details, "epoch": epoch}  # [LOG]
                        for i, param_group in enumerate(optimizer.param_groups):
                            wandb_dict[f"lr/group_{i}"] = param_group['lr']
                        wandb.log(wandb_dict, step=global_step, commit=False)  # [VIS] Commit once after media.
                    
                    if writer is not None:
                        for k, v in loss_details.items():
                            if isinstance(v, (int, float)):
                                writer.add_scalar(f"train/{k}", v, global_step)
                        for i, param_group in enumerate(optimizer.param_groups):
                            writer.add_scalar(f"lr/group_{i}", param_group['lr'], global_step)
                        writer.add_scalar("train/epoch", epoch, global_step)
                        for k, v in system_details.items():  # [LOG]
                            writer.add_scalar(k, v, global_step)

                    images_since_log = 0  # [LOG]
                    time_last_log = time.time()  # [LOG]

                # Visualization
                if accelerator.is_main_process and visual_due:  # [VIS] Original export block retained.
                    logger.info(f"Generating visualization at step {global_step}...")
                    save_pts_dir = os.path.join(save_dir, f'epoch-{epoch}')
                    Path(save_pts_dir).mkdir(parents=True, exist_ok=True)
                    
                    try:
                        with torch.no_grad():
                            predictions_0 = select_first_batch(predictions)
                            get_world_points_from_depth(predictions_0)
                            
                            glbscene = predictions_to_glb(
                                predictions_0,
                                conf_thres=cfg.get("vis_conf_threshold", 0.2),
                                filter_by_frames=cfg.get("vis_filter_by_frames", "All"),
                                mask_black_bg=cfg.get("vis_mask_black_bg", False),
                                mask_white_bg=cfg.get("vis_mask_white_bg", False),
                                show_cam=cfg.get("vis_show_cam", True),
                                mask_sky=cfg.get("vis_mask_sky", False),
                                target_dir=save_pts_dir,
                                prediction_mode=cfg.get("vis_prediction_mode", "Predicted Depth"),
                            )
                            
                            glb_path = os.path.join(save_pts_dir, f'glbscene_{global_step}.glb')
                            glbscene.export(file_obj=glb_path)
                            logger.info(f"Visualization saved to {glb_path}")
                            
                            if cfg.get("wandb", False):
                                # [VIS] Store the downloadable GLB before requesting an interactive preview.
                                artifact = wandb.Artifact(
                                    f"scene-{wandb.run.id}-{global_step}",
                                    type="reconstruction",
                                )
                                artifact.add_file(glb_path)
                                wandb.log_artifact(artifact)
                                wandb.log(
                                    {"visualization": wandb.Object3D(glb_path)},
                                    step=global_step,
                                    commit=False,
                                )
                            
                            del glbscene, predictions_0
                            gc.collect()
                    except Exception as e:
                        logger.warning(f"Failed to generate visualization: {e}")

                # [VIS] Commit metrics and media at the same training step.
                if accelerator.is_main_process and cfg.get("wandb", False) and (log_due or visual_due):
                    wandb.log({}, step=global_step)
                
                # Checkpointing
                if global_step % cfg.get("checkpointing_steps", 10000) == 0:  # [FIX] All ranks participate.
                    # Calculate completed epochs based on global_step
                    completed_epochs = epoch + int(last_batch)  # [FIX]
                    save_path = os.path.join(save_dir, f"checkpoint-{completed_epochs}-{global_step}")
                    logger.info(f"Saving checkpoint to {save_path}...")
                    save_checkpoint(accelerator, save_path, train_state, meta_path)  # [FIX]
                    logger.info(f"Checkpoint saved successfully")

                # [LOG] Controlled smoke run; stop only after an optimizer update.
                if max_steps is not None and global_step >= max_steps:
                    stop_training = True
                    break
        
        progress_bar.close()

        # [FIX] The final partial group was already updated inside the loop.
        # Do not perform a second optimizer step here.
        if stop_training and step + 1 < actual_local_batches:
            logger.info(f"Stopped at max_steps={max_steps}")
            break
        
        logger.info("=" * 60)
        logger.info(f"Epoch {epoch + 1} completed - Global step: {global_step}")
        logger.info("=" * 60)

        # [FIX] The next position is the start of the following epoch.
        train_state.update({
            "epoch": epoch + 1,
            "microbatch_in_epoch": 0,
            "global_step": global_step,
        })
        
        if cfg.get("save_each_epoch", True):  # [FIX] All ranks participate.
            epoch_save_path = os.path.join(save_dir, f"checkpoint-epoch-{epoch + 1}")
            logger.info(f"Saving end-of-epoch checkpoint to {epoch_save_path}...")
            save_checkpoint(accelerator, epoch_save_path, train_state, meta_path)  # [FIX]
        
        gc.collect()
        torch.cuda.empty_cache()

        if stop_training:  # [LOG]
            break
    
    # Training completed
    logger.info("=" * 60)
    logger.info("Training Completed!")
    logger.info("=" * 60)

    # [LOG] Preserve earlier metadata fields.
    if accelerator.is_main_process:
        meta["final_step"] = global_step
        meta["prior_diagnostics_rank0"] = dict(aggregator.prior_stats)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
    accelerator.wait_for_everyone()
    
    # [FIX] Final checkpoint restored; all ranks participate.
    if cfg.get("save_final_checkpoint", True):
        final_save_path = os.path.join(save_dir, "final_checkpoint")
        logger.info(f"Saving final checkpoint to {final_save_path}...")
        save_checkpoint(accelerator, final_save_path, train_state, meta_path)
        logger.info("Final checkpoint saved successfully")

    if accelerator.is_main_process:
        if cfg.get("wandb", False):
            wandb.finish()
            logger.info("WandB logging finished")
        
        if writer is not None:
            writer.close()
            logger.info("TensorBoard logging finished")
    
    logger.info("All done!")