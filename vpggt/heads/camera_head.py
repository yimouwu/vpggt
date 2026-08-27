# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from vpggt.layers import Mlp
from vpggt.layers.block import Block
from vpggt.heads.head_act import activate_pose


class CameraHead(nn.Module):
    """
    CameraHead predicts camera parameters from token representations using iterative refinement.

    It applies a series of transformer blocks (the "trunk") to dedicated camera tokens.
    
    ───────────────────── Prior Residual Connection ──────────────────────────────
    Iteration 0 ALWAYS runs bitwise as the base model (adaLN condition = learned empty 
    pose token, no additive base), with or without a prior. On anchored frames its only
    extra role is to supply the per-item translation-gauge scalar s (norm only, 
    never direction). AFTER iteration 0 is logged, the prediction on anchored frames
    is REPLACED in closed form by the rescaled prior (the anchor, detached); 
    iterations 1..3 then refine it under their pretraining contract (condition = current estimate,
    output = additive correction). Every pathway performs exactly the job it was pretrained for;
    the single new operation is a zero-parameter output swap.

    Identity-initialized extensions:
      anchor_gate / gate_trainable : per-iteration (1..3) per-channel factor on
          the refinement DELTAS only; the anchor coefficient is pinned to 1
          (the identity path is never gated). 1.0 -> bitwise A1;
          0.0 -> return the anchor exactly (M* self-check). Buffer by default,
          nn.Parameter when gate_trainable (27 scalars, probe-gamma / A3).
      use_innov_cond : A2, adds psi(m*(pred - anchor)) to the adaLN condition,
          psi zero-init (explicit innovation channel).
      use_innov_gate : A3+, input-dependent gate 1 + tanh(g([delta, innov])),
          g zero-init ('learned Kalman gain', identity at init).
    """

    def __init__(
        self,
        dim_in: int = 2048,
        trunk_depth: int = 4,
        pose_encoding_type: str = "absT_quaR_FoV",
        num_heads: int = 16,
        mlp_ratio: int = 4,
        init_values: float = 0.01,
        trans_act: str = "linear",
        quat_act: str = "linear",
        fl_act: str = "relu",  # Field of view activations: ensures FOV values are positive.
        use_prior_init: bool = False,  # A1 - prior residual connection 
        # prior_anchor_mode: str = "gauge_aligned",   # {"raw","gauge_aligned","rot_fov"}
        anchor_gate=1.0,               # scalar or (t, r, f); identity default
        gate_trainable: bool = False,      # ── A3 probe-gamma
        use_innov_cond: bool = False,      # ── A2
        use_innov_gate: bool = False,      # ── A3+
    ):
        super().__init__()

        if pose_encoding_type == "absT_quaR_FoV":
            self.target_dim = 9
        else:
            raise ValueError(f"Unsupported camera encoding type: {pose_encoding_type}")

        self.trans_act = trans_act
        self.quat_act = quat_act
        self.fl_act = fl_act
        self.trunk_depth = trunk_depth

        # Build the trunk using a sequence of transformer blocks.
        self.trunk = nn.Sequential(
            *[
                Block(
                    dim=dim_in,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                )
                for _ in range(trunk_depth)
            ]
        )

        # Normalizations for camera token and trunk output.
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)

        # Learnable empty camera pose token.
        # NOTE: attribute names 'Learnable empty camera pose token' below are checkpoint keys, do not rename.
        self.empty_pose_tokens = nn.Parameter(torch.zeros(1, 1, self.target_dim))
        self.embed_pose = nn.Linear(self.target_dim, dim_in)

        # Module for producing modulation parameters: shift, scale, and a gate.
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim_in, 3 * dim_in, bias=True))

        # Adaptive layer normalization without affine parameters.
        self.adaln_norm = nn.LayerNorm(dim_in, elementwise_affine=False, eps=1e-6)
        self.pose_branch = Mlp(
            in_features=dim_in,
            hidden_features=dim_in // 2,
            out_features=self.target_dim,
            drop=0,
        )
        
        # prior residual connection flags
        self.use_prior_init = use_prior_init

        # A3 static gate on refinement deltas (iterations 1..3): [3, 1, 1, 9].
        # Sized for the default 4-iteration head; iteration 0 has no gated
        # delta (it supplies the gauge and is then replaced by the anchor).
        gt_, gr_, gf_ = (tuple(anchor_gate) if isinstance(anchor_gate, (tuple, list))
                         else (float(anchor_gate),) * 3)
        gate_init = torch.tensor([gt_] * 3 + [gr_] * 4 + [gf_] * 2,
                                 dtype=torch.float32).view(1, 1, 1, 9).repeat(3, 1, 1, 1)
        if gate_trainable:
            self.anchor_gate_vec = nn.Parameter(gate_init)
        else:
            self.register_buffer("anchor_gate_vec", gate_init, persistent=False)

        # A2 innovation conditioning: zero-init => step-0 bitwise baseline.
        self.use_innov_cond = use_innov_cond
        if use_innov_cond:
            self.embed_innov = nn.Linear(self.target_dim, dim_in, bias=True)
            nn.init.zeros_(self.embed_innov.weight)
            nn.init.zeros_(self.embed_innov.bias)

        # A3+ input-dependent gate: reads the proposed correction and the
        # innovation, outputs a per-channel factor in (0, 2), identity at init.
        self.use_innov_gate = use_innov_gate
        if use_innov_gate:
            self.gate_mlp = nn.Sequential(
                nn.Linear(3 * self.target_dim, 32, bias=True),   # [delta, innov, disparity]
                nn.SiLU(),
                nn.Linear(32, self.target_dim, bias=True),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, aggregated_tokens_list: list, num_iterations: int = 4, prior_pose_enc: torch.Tensor = None, prior_mask: torch.Tensor = None) -> list:
        """
        Forward pass to predict camera parameters.

        Args:
            aggregated_tokens_list (list): List of token tensors from the network;
                the last tensor is used for prediction.
            num_iterations (int, optional): Number of iterative refinement steps. Defaults to 4.
            prior_pose_enc (torch.Tensor, optional): Prior camera pose encoding [B,S,9].   
            prior_mask (torch.Tensor, optional): 1 on frames carrying a prior [B,S].       

        Returns:
            list: A list of predicted camera encodings (post-activation) from each iteration.
        """
        # Use tokens from the last block for camera prediction.
        tokens = aggregated_tokens_list[-1]

        # Extract the camera tokens
        pose_tokens = tokens[:, :, 0]
        pose_tokens = self.token_norm(pose_tokens)
        
        pred_pose_enc_list = self.trunk_fn(pose_tokens, num_iterations, prior_pose_enc, prior_mask)
        return pred_pose_enc_list

    def trunk_fn(self, pose_tokens: torch.Tensor, num_iterations: int, prior_pose_enc: torch.Tensor = None, prior_mask: torch.Tensor = None) -> list:
        """
        Iteratively refine camera pose predictions.
        """
        B, S, C = pose_tokens.shape  # S is expected to be 1.    # [B, S, C]; the trunk attends ACROSS the S frames.
        pred_pose_enc = None
        pred_pose_enc_list = []
        
        # ── anchor state. ──
        anchor_on = (self.use_prior_init and prior_pose_enc is not None
                     and prior_mask is not None and bool(prior_mask.any()))
        m = prior_mask.to(pose_tokens.dtype).unsqueeze(-1) if anchor_on else None   # [B,S,1]
        prior = prior_pose_enc.to(pose_tokens.dtype) if anchor_on else None
        anchor = None

        for it in range(num_iterations):
            # Use a learned empty pose for the first iteration.
            if pred_pose_enc is None:
                module_input = self.embed_pose(self.empty_pose_tokens.expand(B, S, -1))
            else:
                # Detach the previous prediction to avoid backprop through time.
                pred_pose_enc = pred_pose_enc.detach()
                module_input = self.embed_pose(pred_pose_enc)
                if self.use_innov_cond and anchor is not None:
                    module_input = module_input + self.embed_innov(m * (pred_pose_enc - anchor))

            # Generate modulation parameters and split them into shift, scale, and gate components.
            shift_msa, scale_msa, gate_msa = self.poseLN_modulation(module_input).chunk(3, dim=-1)

            # Adaptive layer normalization and modulation.
            pose_tokens_modulated = gate_msa * modulate(self.adaln_norm(pose_tokens), shift_msa, scale_msa)
            pose_tokens_modulated = pose_tokens_modulated + pose_tokens

            pose_tokens_modulated = self.trunk(pose_tokens_modulated)
            # Compute the delta update for the pose encoding.
            pred_pose_enc_delta = self.pose_branch(self.trunk_norm(pose_tokens_modulated))

            if pred_pose_enc is None:
                pred_pose_enc = pred_pose_enc_delta
            elif anchor is not None:                                    # gated residual
                # Anchored frames: delta may be gated; the anchor term is never
                # gated. Identity gate (all ones) reproduces plain addition bitwise.
                gi = min(it - 1, self.anchor_gate_vec.shape[0] - 1)   # was hard-coded [it-1]
                g = self.anchor_gate_vec[gi].to(pred_pose_enc.dtype)           # [1,1,9]
                if self.use_innov_gate:                                 
                    innov = m * (pred_pose_enc - anchor)
                    g = g * (1.0 + torch.tanh(self.gate_mlp(
                        torch.cat([pred_pose_enc_delta, innov, disparity], dim=-1))))
                pred_pose_enc = pred_pose_enc + (m * g + (1.0 - m)) * pred_pose_enc_delta
            else:
                pred_pose_enc = pred_pose_enc + pred_pose_enc_delta

            # Apply final activation functions for translation, quaternion, and field-of-view.
            activated_pose = activate_pose(
                pred_pose_enc,
                trans_act=self.trans_act,
                quat_act=self.quat_act,
                fl_act=self.fl_act,
            )
            pred_pose_enc_list.append(activated_pose)
            
            # ── base swap AFTER logging iteration 0. The logged IT0 is
            # the base model's own estimate (supplies the gauge); the swap is closed
            # form (no forward pass); the detach freezes the anchor so iterations
            # 1..3 keep residual-connection semantics (gradients flow only into deltas).
            if anchor_on and it == 0:
                vision_it0 = pred_pose_enc.detach()          # the vision read-out, pre-swap
                pred_pose_enc = self._gauge_align(prior, m, pred_pose_enc)
                anchor = pred_pose_enc.detach()
                disparity = m * (vision_it0 - anchor)        # TRUE innovation: vision vs prior

        return pred_pose_enc_list
    
    def _gauge_align(self, prior, m, pred):        # was @staticmethod
            num = (pred[..., :3].norm(dim=-1, keepdim=True) * m).sum(dim=1, keepdim=True)
            den = (prior[..., :3].norm(dim=-1, keepdim=True) * m).sum(dim=1, keepdim=True)
            s = torch.where(den > 1e-4, num / den.clamp(min=1e-6), torch.ones_like(num))
            self._last_gauge_s = s.detach().float().mean()
            anchor = torch.cat([s * prior[..., :3], prior[..., 3:]], dim=-1)
            return m * anchor + (1.0 - m) * pred


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Modulate the input tensor using scaling and shifting parameters.
    """
    # modified from https://github.com/facebookresearch/DiT/blob/796c29e532f47bba17c5b9c5eb39b9354b8b7c64/models.py#L19
    return x * (1 + scale) + shift
