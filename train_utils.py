"""
Training utility functions for VPGGT

This module contains helper functions for training setup, including:
- Dataset building
- Model loading
- Optimizer and scheduler setup
- Loss criterion setup
- Logging configuration

License: MIT
"""

import os
import math
import logging
from typing import Any, Optional, Tuple

import torch
import wandb
import numpy as np
import accelerate
import transformers
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter

from accelerate.logging import get_logger

from vpggt.loss import MultitaskLoss
from vpggt.models.vpggt import VPGGT
from vpggt.datasets import get_data_loader

import hashlib

logger = get_logger(__name__, log_level="INFO")


def build_dataset(
    dataset: str,
    batch_size: int,
    num_workers: int,
    test: bool = False
) -> torch.utils.data.DataLoader:
    """
    Build data loader for training or testing.
    
    Args:
        dataset: Dataset configuration string
        batch_size: Batch size
        num_workers: Number of data loading workers
        test: Whether this is a test dataset
        
    Returns:
        DataLoader instance
    """
    split = 'Test' if test else 'Train'
    logger.info(f'Building {split} DataLoader for dataset: {dataset}')
    
    loader = get_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=True,
        shuffle=not test,
        drop_last=not test
    )
    
    logger.info(f"{split} dataset length: {len(loader)}")
    return loader


def setup_logging(accelerator: accelerate.Accelerator) -> None:
    """Setup logging configuration for all processes."""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
    else:
        transformers.utils.logging.set_verbosity_error()


def setup_directories(cfg: Any) -> Tuple[str, str]:
    """
    Setup output and logging directories.
    
    Args:
        cfg: Configuration object
        
    Returns:
        Tuple of (save_dir, logging_dir)
    """
    save_dir = os.path.join(cfg.get("output_dir"), cfg.get("exp_name"))
    logging_dir = os.path.join(save_dir, cfg.get("logging_dir"))
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    return save_dir, logging_dir


def setup_wandb(cfg: Any, save_dir: str) -> None:
    """Setup Weights & Biases logging."""
    if not cfg.get("wandb", False):
        return None
    wandb_dir = os.path.join(save_dir, "wandb"); os.makedirs(wandb_dir, exist_ok=True)
    run = wandb.init(project=cfg.get("wandb_project", "vpggt"), entity=cfg.get("wandb_entity", "vpggt"),
                     name=cfg.get("exp_name"), config=cfg.to_dict(), dir=wandb_dir, settings=wandb.Settings(code_dir="."))
    run.log_code(".", exclude_fn=lambda p: "_legacy" in p or "/outputs/" in p)                    
    logger.info(f"WandB: entity={run.entity} project={run.project} url={run.url}")                   
    return run


def setup_tensorboard(cfg: Any, save_dir: str) -> Optional[SummaryWriter]:
    """
    Setup TensorBoard logging.
    
    Args:
        cfg: Configuration object
        save_dir: Output directory
        
    Returns:
        SummaryWriter instance or None
    """
    if cfg.get("tensorboard", True):
        tensorboard_log_dir = os.path.join(save_dir, "tensorboard")
        os.makedirs(tensorboard_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tensorboard_log_dir)
        logger.info(f"TensorBoard logging initialized at {tensorboard_log_dir}")
        return writer
    return None


def load_model(cfg, device):
    """
    Load the local pretrained checkpoint.

    Returns:
        Tuple of (model, checkpoint SHA256 prefix).
    """
    # [FIX] Check the requested checkpoint before constructing the model.
    path = cfg.get("model_path", None)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"model_path={path!r} not found")

    logger.info("Initializing VPGGT model...")
    model = VPGGT(
        enable_camera=cfg.get("enable_camera", True),
        enable_point=cfg.get("enable_point", True),
        enable_depth=cfg.get("enable_depth", True),
        cam_drop_prob=cfg.get("cam_drop_prob", 0.1),
        depth_drop_prob=cfg.get("depth_drop_prob", 0.1),
        use_prior_init=cfg.get("use_prior_init", False),
        enable_checkpoint=cfg.get("enable_checkpoint", True),
        enable_scale=cfg.get("enable_scale", False),
    )

    logger.info(f"Loading pretrained weights from local path {path}")
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(path)
    else:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    allowed_unexpected = tuple(
        cfg.get("allowed_unexpected_prefixes", ("track_head.",))
    )
    allowed_missing = tuple(
        cfg.get("allowed_missing_prefixes", ())
    )
    bad_unexpected = [
        key for key in unexpected
        if not key.startswith(allowed_unexpected)
    ]
    bad_missing = [
        key for key in missing
        if not key.startswith(allowed_missing)
    ]

    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Checkpoint does not match the model: "
            f"missing={bad_missing[:10]}, "
            f"unexpected={bad_unexpected[:10]}"
        )

    sha = _sha8(path)
    logger.info(
        f"Loaded {path} [sha8={sha}] "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )

    model.requires_grad_(bool(cfg.get("model_requires_grad", True)))
    model.to(device)

    return model, sha


def build_optimizer(model: torch.nn.Module, cfg: Any) -> torch.optim.Optimizer:
    """
    Build optimizer with parameter groups for different learning rates.
    
    Args:
        model: Model instance
        cfg: Configuration object
        
    Returns:
        Optimizer instance
    """
    param_groups = []
    exclude_keys = ["aggregator.patch_embed"]
    
    if cfg.get("patch_embed_freeze", False):
        for param in model.aggregator.patch_embed.parameters():
            param.requires_grad = False
        logger.info("patch_embed parameters are frozen.")
    else:
        param_groups.append({
            "params": model.aggregator.patch_embed.parameters(),
            "lr": cfg.get("lr_patch_embed", cfg.get("lr")),
            "name": "patch_embed"
        })
        logger.info(
            f"patch_embed lr set to "
            f"{cfg.get('lr_patch_embed', cfg.get('lr'))}"
        )

    if cfg.get("enable_camera", False):
        exclude_keys.append("camera_head")
        if cfg.get("camera_head_freeze", False):
            for param in model.camera_head.parameters():
                param.requires_grad = False
            logger.info("camera_head parameters are frozen.")
        else:
            param_groups.append({
                "params": model.camera_head.parameters(),
                "lr": cfg.get("lr_camera_head", cfg.get("lr_head", cfg.get("lr"))),
                "name": "camera_head"
            })
            logger.info(f"camera_head lr set to {cfg.get('lr_camera_head', cfg.get('lr'))}")
    
    if cfg.get("enable_depth", False):
        exclude_keys.append("depth_head")
        if cfg.get("depth_head_freeze", False):
            for param in model.depth_head.parameters():
                param.requires_grad = False
            logger.info("depth_head parameters are frozen.")
        else:
            param_groups.append({
                "params": model.depth_head.parameters(),
                "lr": cfg.get("lr_depth_head", cfg.get("lr_head", cfg.get("lr"))),
                "name": "depth_head"
            })
            logger.info(f"depth_head lr set to {cfg.get('lr_depth_head', cfg.get('lr'))}")
            
    if cfg.get("enable_point", False):
        exclude_keys.append("point_head")
        if cfg.get("point_head_freeze", False):
            for param in model.point_head.parameters():
                param.requires_grad = False
            logger.info("point_head parameters are frozen.")
        else:
            param_groups.append({
                "params": model.point_head.parameters(),
                "lr": cfg.get("lr_point_head", cfg.get("lr_head", cfg.get("lr"))),
                "name": "point_head"
            })
            logger.info(f"point_head lr set to {cfg.get('lr_point_head', cfg.get('lr'))}")

    if cfg.get("enable_scale", False):
        exclude_keys.extend(
            ["aggregator.scale_encoder", "scale_head"]
        )

        scale_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and name.startswith(
                ("aggregator.scale_encoder.", "scale_head.")
            )
        ]

        if not scale_parameters:
            raise RuntimeError(
                "Scale is enabled but no trainable scale parameters were found"
            )

        param_groups.append({
            "params": scale_parameters,
            "lr": cfg.get("lr_scale", 1e-4),
            "name": "scale",
        })

    other_params = [
        p for n, p in model.named_parameters()
        if not any(k in n for k in exclude_keys) and p.requires_grad
    ]
    if len(other_params) > 0:
        param_groups.append({
            "params": other_params,
            "lr": cfg.get("lr"),
            "name": "other"
        })
    
    optimizer_type = cfg.get("optimizer_type", "adamw").lower()
    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(cfg.get("adam_beta1", 0.9), cfg.get("adam_beta2", 0.95)),
            eps=cfg.get("adam_epsilon", 1e-8),
            weight_decay=cfg.get("adam_weight_decay", 0.01)
        )
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
    
    opt_ids = [id(p) for pg in optimizer.param_groups for p in pg["params"]]
    grad_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(opt_ids) == len(set(opt_ids)), "a parameter appears in two optimizer groups"
    assert set(opt_ids) == grad_ids and len(grad_ids) > 0, "optimizer groups != trainable parameter set"

    logger.info(f"Optimizer created: {optimizer_type}")
    n_opt = 0
    for i, pg in enumerate(optimizer.param_groups):
        n = sum(p.numel() for p in pg["params"])
        n_opt += n
        logger.info(f"  Group {i} ({pg['name']}): lr={pg['lr']} params={n:,}")

    n_all = sum(p.numel() for p in model.parameters())
    n_grad = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"TRAINABLE {n_grad:,} / {n_all:,} "
        f"({100 * n_grad / n_all:.2f}%)  optimizer covers {n_opt:,}"
    )

    return optimizer

def build_loss_criterion(cfg: Any) -> MultitaskLoss:
    """
    Build multi-task loss criterion.
    
    Args:
        cfg: Configuration object
        
    Returns:
        MultitaskLoss instance
    """
    criterion = MultitaskLoss(
        camera={
            "weight": cfg.get("camera_loss_weight", 5.0),
            "loss_type": cfg.get("camera_loss_type", "l1")
        },
        depth={
            "weight": cfg.get("depth_loss_weight", 1.0),
            "gradient_loss_fn": cfg.get("depth_gradient_loss_fn", "grad"),
            "valid_range": cfg.get("depth_valid_range", 0.98)
        },
        point={
            "weight": cfg.get("point_loss_weight", 1.0),
            "gradient_loss_fn": cfg.get("point_gradient_loss_fn", "normal"),
            "valid_range": cfg.get("point_valid_range", 0.98)
        },
        scale={
            "weight": cfg.get("scale_loss_weight", 1.0),
            "min_depth_pixels": cfg.get(
                "scale_min_depth_pixels", 100
            ),
        } if cfg.get("enable_scale", False) else None,
    )
    
    logger.info("Loss criterion initialized:")
    logger.info(f"  Camera loss weight: {cfg.get('camera_loss_weight', 5.0)}")
    logger.info(f"  Depth loss weight: {cfg.get('depth_loss_weight', 1.0)}")
    logger.info(f"  Point loss weight: {cfg.get('point_loss_weight', 1.0)}")
    if cfg.get("enable_scale", False):
        logger.info(
            "Scale loss: detached balanced depth/pose log-ratio target, "
            f"log-L1 weight={cfg.get('scale_loss_weight', 1.0)}"
        )
    return criterion


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    eta_min_factor: float = 0.05
) -> LambdaLR:
    """
    Build a learning rate scheduler with linear warmup and cosine decay.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return eta_min_factor + (1.0 - eta_min_factor) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)


def _sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()[:8]