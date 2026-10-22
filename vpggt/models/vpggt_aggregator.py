import logging
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List

from vpggt.layers import PatchEmbed
from vpggt.layers.block import Block
from vpggt.utils.pose_enc import extri_intri_to_pose_encoding
from torch.utils.checkpoint import checkpoint
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.models.aggregator import Aggregator, slice_expand_and_flatten
from vpggt.heads.scale_head import (
    ScaleEncoder,
    metric_sample_flag,
)

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

class ZeroAggregator(Aggregator):
    def __init__(self, img_size=518, 
                 patch_size=14, 
                 embed_dim=1024, 
                 depth=24, 
                 num_heads=16, 
                 mlp_ratio=4, 
                 num_register_tokens=4, 
                 block_fn=Block, 
                 pose_hidden_dim=9,
                 cam_drop_prob=0.1,
                 depth_drop_prob=0.1,
                 qkv_bias=True, 
                 proj_bias=True, 
                 ffn_bias=True, 
                 patch_embed="dinov2_vitl14_reg", 
                 aa_order=["frame", "global"], 
                 aa_block_size=1, 
                 qk_norm=True, 
                 rope_freq=100, 
                 init_values=0.01,
                 enable_checkpoint=True,
                 enable_scale=False):
        super().__init__(img_size, 
                         patch_size, 
                         embed_dim, 
                         depth, 
                         num_heads, 
                         mlp_ratio, 
                         num_register_tokens, 
                         block_fn,
                         qkv_bias, 
                         proj_bias, 
                         ffn_bias, 
                         patch_embed, 
                         aa_order, 
                         aa_block_size, 
                         qk_norm, 
                         rope_freq, 
                         init_values)
        
        
        self.cam_drop_prob = cam_drop_prob
        self.depth_drop_prob = depth_drop_prob
        self.patch_start_idx = 1 + num_register_tokens
        self.depth_placeholder = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.use_checkpoint = enable_checkpoint
        self.num_groups = self.aa_block_num + 1
        self.pose_embeddings   = nn.ModuleList()
        self.camera_adapters   = nn.ModuleList()

        for _ in range(self.num_groups):
            # pose_embedding
            pose_emb = nn.Linear(pose_hidden_dim, embed_dim)
            
            # camera adapter (zero init)
            cam_adapt = nn.Linear(embed_dim, embed_dim, bias=True)
            nn.init.zeros_(cam_adapt.weight)
            nn.init.zeros_(cam_adapt.bias)

            self.pose_embeddings.append(pose_emb)
            self.camera_adapters.append(cam_adapt)
            
        self.depth_patch_embed = PatchEmbed(img_size=img_size,
                                            patch_size=patch_size,
                                            in_chans=2,
                                            embed_dim=embed_dim)

        self.prior_rng = None
        self.prior_stats = dict(calls=0, S=0, cam_empty=0, cam_frames=0, dep_empty=0, dep_frames=0)
        
        self.enable_scale = bool(enable_scale)

        if self.enable_scale:
            if list(self.aa_order) != ["frame", "global"]:
                raise ValueError(
                    "The scale-token implementation requires "
                    "aa_order=['frame', 'global']"
                )

            self.scale_encoder = ScaleEncoder(dim=embed_dim)
        
    def _match_dtype(self, x, reference):
        return x.to(dtype=reference.dtype, device=reference.device)
    
    def normalize_extrinsics(self, extrinsics, return_scale=False):
        B, S, _, _ = extrinsics.shape
        device = extrinsics.device

        extrinsics_homog = torch.cat(
            [
                extrinsics,
                torch.zeros(
                    (B, S, 1, 4),
                    device=device,
                    dtype=extrinsics.dtype,
                ),
            ],
            dim=-2,
        )
        extrinsics_homog[:, :, -1, -1] = 1.0

        first_cam_extrinsic_inv = closed_form_inverse_se3(
            extrinsics_homog[:, 0]
        )
        new_extrinsics = torch.matmul(
            extrinsics_homog,
            first_cam_extrinsic_inv.unsqueeze(1),
        )

        factor = extrinsics.new_ones(B)
        observable = torch.zeros(
            B,
            device=device,
            dtype=torch.bool,
        )

        if S > 1:
            translations = new_extrinsics[:, :, :3, 3]
            reference_translation = translations[:, 0:1, :]

            relative_distances = torch.norm(
                translations - reference_translation,
                dim=-1,
            )[:, 1:]

            raw_scale = relative_distances.mean(
                dim=1,
                keepdim=True,
            )
            scale = raw_scale.clamp(min=1e-6)

            new_extrinsics[:, :, :3, 3] /= scale.unsqueeze(-1)

            factor = scale[:, 0]
            observable = (
                torch.isfinite(raw_scale[:, 0])
                & (raw_scale[:, 0] > 1e-6)
            )

        normalized = new_extrinsics[:, :, :3]

        if return_scale:
            return normalized, factor.detach(), observable

        return normalized
    
    def normalize_depth(
        self,
        depth,
        mask,
        eps=1e-8,
        return_scale=False,
    ):
        """
        depth: [B,V,H,W,1]
        mask:  [B,V,H,W]

        Preserve the existing sample-level normalization over all selected
        depth views. Optionally return the actual divisor.
        """
        if depth.ndim != 5 or depth.shape[-1] != 1:
            raise ValueError("depth must have shape [B,V,H,W,1]")

        if depth.shape[:4] != mask.shape:
            raise ValueError(
                "mask and depth must have the same first four dimensions"
            )

        B = depth.shape[0]
        depth_squeezed = depth.squeeze(-1)
        normalized = torch.zeros_like(depth_squeezed)

        factor = depth.new_ones(B)
        observable = torch.zeros(
            B,
            device=depth.device,
            dtype=torch.bool,
        )

        for b in range(B):
            valid_values = depth_squeezed[b][mask[b] > 0]

            if valid_values.numel() == 0:
                continue

            mean = valid_values.mean()
            divisor = mean + eps

            normalized[b] = torch.where(
                mask[b] > 0,
                depth_squeezed[b] / divisor,
                torch.zeros_like(depth_squeezed[b]),
            )

            factor[b] = divisor
            observable[b] = torch.isfinite(mean) & (mean > 0)

        normalized = normalized.unsqueeze(-1)

        if return_scale:
            return normalized, factor.detach(), observable

        return normalized
    
    def select_camera_prior(self, S, cam_drop_prob=0.1, rng=None):
        rng = rng if rng is not None else np.random.default_rng()

        if rng.random() < cam_drop_prob:
            return []

        k = rng.integers(0, S + 1)
        if k == 0:
            return []

        # Select k in sequence starting from 0
        idx = list(range(k))

        return idx
    
    def select_depth_prior(self, S, depth_drop_prob=0.1, rng=None):
        rng = rng if rng is not None else np.random.default_rng()

        if rng.random() < depth_drop_prob:
            return []

        k = rng.integers(0, S + 1)
        if k == 0:
            return []

        idx = rng.choice(S, size=k, replace=False)

        return sorted(idx.tolist())
    

    def forward(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        depth: torch.Tensor,
        mask: torch.Tensor,
        pose_is_metric=False,
        depth_is_metric=False,
    ) -> tuple:
        B, S, C_in, H, W = images.shape
        
        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)
            
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        K, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        scale_token = None

        if self.enable_scale:
            scale_factors = torch.ones(
                B, 2, device=depth.device, dtype=torch.float32
            )
            scale_valid = torch.zeros(
                B, 2, device=depth.device, dtype=torch.bool
            )
            scale_coverage = torch.zeros(
                B, 2, device=depth.device, dtype=torch.float32
            )

        camera_prior_index = self.select_camera_prior(S, self.cam_drop_prob, rng=self.prior_rng) if extrinsics is not None else []
        depth_prior_index  = self.select_depth_prior(S, self.depth_drop_prob, rng=self.prior_rng)
        st = self.prior_stats; st["calls"] += 1; st["S"] += S
        st["cam_empty"] += int(len(camera_prior_index) == 0); st["cam_frames"] += len(camera_prior_index)
        st["dep_empty"] += int(len(depth_prior_index) == 0);  st["dep_frames"] += len(depth_prior_index)
        
        if len(camera_prior_index) != 0:
            camera_prior_length = len(camera_prior_index)
            camera_idx_tensor = torch.tensor(camera_prior_index, device=depth.device)

            extrinsics_selected = torch.index_select(extrinsics, dim=1, index=camera_idx_tensor)
            intrinsics_selected = torch.index_select(intrinsics, dim=1, index=camera_idx_tensor)

            # [FIX / GEOM] Keep geometric normalization and pose encoding in fp32.
            with torch.amp.autocast("cuda", enabled=False):
                if self.enable_scale:
                    (
                        extrinsics_prior_normalized,
                        pose_factor,
                        pose_observable,
                    ) = self.normalize_extrinsics(
                        extrinsics_selected.float(),
                        return_scale=True,
                    )

                    scale_factors[:, 0] = pose_factor
                    scale_valid[:, 0] = pose_observable
                    scale_coverage[:, 0] = (
                        len(camera_prior_index) / float(S)
                    )
                else:
                    extrinsics_prior_normalized = self.normalize_extrinsics(
                        extrinsics_selected.float()
                    )
                pose_encoding = extri_intri_to_pose_encoding(
                    extrinsics=extrinsics_prior_normalized,
                    intrinsics=intrinsics_selected.float(),
                    image_size_hw=(H, W),
                    pose_encoding_type="absT_quaR_FoV",
                )
            prior_camera_token = self.pose_embeddings[0](pose_encoding).view(B * camera_prior_length, C).unsqueeze(1)
            
            device = depth.device
            camera_full = torch.zeros(K, 1, C, device=device, dtype=camera_token.dtype)

            camera_rows = (torch.arange(B, device=device).unsqueeze(1) * S + camera_idx_tensor.unsqueeze(0)).reshape(-1)
            camera_full[camera_rows] = prior_camera_token.to(dtype=camera_token.dtype)
            prior_camera_token = camera_full
        else:
            pose_encoding = None
            prior_camera_token = torch.zeros(K, 1, C, device=depth.device, dtype=camera_token.dtype)


        if len(depth_prior_index) != 0:
            depth_prior_length = len(depth_prior_index)
            idx_tensor = torch.tensor(depth_prior_index, device=depth.device)

            depth_selected = torch.index_select(depth, dim=1, index=idx_tensor)   # [B, gt_len, H, W]
            mask_selected  = torch.index_select(mask,  dim=1, index=idx_tensor)   # [B, gt_len, H, W]

            if self.enable_scale:
                with torch.autocast(
                    device_type=depth.device.type,
                    enabled=False,
                ):
                    (
                        depth_prior_normalized,
                        depth_factor,
                        depth_observable,
                    ) = self.normalize_depth(
                        depth_selected.float(),
                        mask_selected,
                        return_scale=True,
                    )

                    scale_factors[:, 1] = depth_factor
                    scale_valid[:, 1] = depth_observable
                    scale_coverage[:, 1] = (
                        (mask_selected > 0).sum(dim=(1, 2, 3)).float()
                        / float(S * H * W)
                    )
            else:
                depth_prior_normalized = self.normalize_depth(
                    depth_selected,
                    mask_selected,
                )

            depth_prior_normalized = depth_prior_normalized.view(B * depth_prior_length, 1, H, W)
            mask_selected = mask_selected.view(B * depth_prior_length, 1, H, W)

            depthmaps = torch.cat([depth_prior_normalized, mask_selected], dim=1)
            depthmaps = self._match_dtype(depthmaps, self.depth_patch_embed.proj.weight)
            prior_depth_token = self.depth_patch_embed(depthmaps)

            device = depth.device
            depth_full = self.depth_placeholder.expand(K, P, C).clone()

            rows = (torch.arange(B, device=device).unsqueeze(1) * S + idx_tensor.unsqueeze(0)).reshape(-1)
            depth_full[rows] = prior_depth_token.to(dtype=patch_tokens.dtype)  # [B*gt_len, P, C]
            prior_depth_token = depth_full                                   # [B*S, P, C]
        else:
            prior_depth_token = self.depth_placeholder.expand(K, P, C)

        # scatter the normalized prior to per-frame [B,S,9] + mask,
        # consumed by the camera head. fp32; same gauge as the conditioning path.
        prior_pose_enc_full = torch.zeros(B, S, 9, device=depth.device, dtype=torch.float32)
        prior_mask = torch.zeros(B, S, device=depth.device, dtype=torch.float32)
        if len(camera_prior_index) != 0:
            prior_pose_enc_full[:, camera_idx_tensor] = pose_encoding.to(torch.float32)
            prior_mask[:, camera_idx_tensor] = 1.0

        camera_token = camera_token + self.camera_adapters[0](prior_camera_token)
        patch_tokens = patch_tokens + prior_depth_token
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        if self.enable_scale:
            scale_valid[:, 0] &= metric_sample_flag(
                pose_is_metric,
                B,
                depth.device,
            )
            scale_valid[:, 1] &= metric_sample_flag(
                depth_is_metric,
                B,
                depth.device,
            )

            with torch.autocast(
                device_type=depth.device.type,
                enabled=False,
            ):
                scale_token = self.scale_encoder(
                    scale_factors,
                    scale_valid,
                    scale_coverage,
                )

            scale_token = scale_token.to(dtype=tokens.dtype)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

        if pos is not None and self.patch_start_idx > 0:  # [FIX] # if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        P_old = P
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for index in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos, index = index + 1, camera_prior_index = camera_prior_index,
                        pose_encoding=pose_encoding, register_shape = register_token.shape, P_old = P_old
                    )
                elif attn_type == "global":
                    if self.enable_scale:
                        (
                            tokens,
                            global_idx,
                            global_intermediates,
                            scale_token,
                        ) = self._process_global_attention_with_scale(
                            tokens=tokens,
                            scale_token=scale_token,
                            B=B,
                            S=S,
                            P=P,
                            C=C,
                            global_idx=global_idx,
                            pos=pos,
                        )
                    else:
                        (
                            tokens,
                            global_idx,
                            global_intermediates,
                        ) = self._process_global_attention(
                            tokens,
                            B,
                            S,
                            P,
                            C,
                            global_idx,
                            pos=pos,
                        )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        
        # return output_list, self.patch_start_idx, prior_pose_enc_full, prior_mask
        result = (
            output_list,
            self.patch_start_idx,
            prior_pose_enc_full,
            prior_mask,
        )

        if self.enable_scale:
            scale_info = {
                "token": scale_token,
                "valid": scale_valid.detach(),
            }
            return result + (scale_info,)

        return result


    def inference(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        depth: torch.Tensor,
        mask: torch.Tensor,
        depth_prior_index: List[int],
        camera_prior_index: List[int],
        pose_is_metric=False,
        depth_is_metric=False,
    ) -> tuple:
        B, S, C_in, H, W = images.shape
        
        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        camera_prior_index = self._check_prior_index(camera_prior_index, S, "camera_prior_index", need_first=True)
        depth_prior_index  = self._check_prior_index(depth_prior_index,  S, "depth_prior_index",  need_first=False)

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)
            
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        K, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        scale_token = None

        if self.enable_scale:
            scale_factors = torch.ones(
                B, 2, device=depth.device, dtype=torch.float32
            )
            scale_valid = torch.zeros(
                B, 2, device=depth.device, dtype=torch.bool
            )
            scale_coverage = torch.zeros(
                B, 2, device=depth.device, dtype=torch.float32
            )
        
        if len(camera_prior_index) != 0:
            camera_prior_length = len(camera_prior_index)
            camera_idx_tensor = torch.tensor(camera_prior_index, device=depth.device)

            extrinsics_selected = torch.index_select(extrinsics, dim=1, index=camera_idx_tensor)
            intrinsics_selected = torch.index_select(intrinsics, dim=1, index=camera_idx_tensor)

            # [FIX / GEOM] Keep geometric normalization and pose encoding in fp32.
            with torch.amp.autocast("cuda", enabled=False):
                if self.enable_scale:
                    (
                        extrinsics_prior_normalized,
                        pose_factor,
                        pose_observable,
                    ) = self.normalize_extrinsics(
                        extrinsics_selected.float(),
                        return_scale=True,
                    )

                    scale_factors[:, 0] = pose_factor
                    scale_valid[:, 0] = pose_observable
                    scale_coverage[:, 0] = (
                        len(camera_prior_index) / float(S)
                    )
                else:
                    extrinsics_prior_normalized = self.normalize_extrinsics(
                        extrinsics_selected.float()
                    )
                pose_encoding = extri_intri_to_pose_encoding(
                    extrinsics=extrinsics_prior_normalized,
                    intrinsics=intrinsics_selected.float(),
                    image_size_hw=(H, W),
                    pose_encoding_type="absT_quaR_FoV",
                )
            prior_camera_token = self.pose_embeddings[0](pose_encoding).view(B * camera_prior_length, C).unsqueeze(1)
            
            device = depth.device
            camera_full = torch.zeros(K, 1, C, device=device, dtype=camera_token.dtype)

            camera_rows = (torch.arange(B, device=device).unsqueeze(1) * S + camera_idx_tensor.unsqueeze(0)).reshape(-1)
            camera_full[camera_rows] = prior_camera_token.to(dtype=camera_token.dtype)
            prior_camera_token = camera_full
        else:
            pose_encoding = None
            prior_camera_token = torch.zeros(K, 1, C, device=depth.device, dtype=camera_token.dtype)


        if len(depth_prior_index) != 0:
            depth_prior_length = len(depth_prior_index)
            idx_tensor = torch.tensor(depth_prior_index, device=depth.device)

            depth_selected = torch.index_select(depth, dim=1, index=idx_tensor)
            mask_selected = torch.index_select(mask, dim=1, index=idx_tensor)
            
            if self.enable_scale:
                with torch.autocast(
                    device_type=depth.device.type,
                    enabled=False,
                ):
                    (
                        depth_prior_normalized,
                        depth_factor,
                        depth_observable,
                    ) = self.normalize_depth(
                        depth_selected.float(),
                        mask_selected,
                        return_scale=True,
                    )

                    scale_factors[:, 1] = depth_factor
                    scale_valid[:, 1] = depth_observable
                    scale_coverage[:, 1] = (
                        (mask_selected > 0).sum(dim=(1, 2, 3)).float()
                        / float(S * H * W)
                    )
            else:
                depth_prior_normalized = self.normalize_depth(
                    depth_selected,
                    mask_selected,
                )
            
            depth_prior_normalized = depth_prior_normalized.view(B * depth_prior_length, 1, H, W)
            mask_selected = mask_selected.view(B * depth_prior_length, 1, H, W)
            
            depthmaps = torch.cat([depth_prior_normalized, mask_selected], dim=1)
            depthmaps = self._match_dtype(depthmaps, self.depth_patch_embed.proj.weight)
            prior_depth_token = self.depth_patch_embed(depthmaps)
            
            device = depth.device
            depth_full  = self.depth_placeholder.expand(K, P, C).clone()

            rows = (torch.arange(B, device=device).unsqueeze(1) * S + idx_tensor.unsqueeze(0)).reshape(-1)
            depth_full[rows]  = prior_depth_token.to(dtype = patch_tokens.dtype)     
            prior_depth_token  = depth_full                       
        else:
            prior_depth_token = self.depth_placeholder.expand(K, P, C)

        # scatter the normalized prior to per-frame [B,S,9] + mask,
        # consumed by the camera head. fp32; same gauge as the conditioning path.
        prior_pose_enc_full = torch.zeros(B, S, 9, device=depth.device, dtype=torch.float32)
        prior_mask = torch.zeros(B, S, device=depth.device, dtype=torch.float32)
        if len(camera_prior_index) != 0:
            prior_pose_enc_full[:, camera_idx_tensor] = pose_encoding.to(torch.float32)
            prior_mask[:, camera_idx_tensor] = 1.0

        camera_token = camera_token + self.camera_adapters[0](prior_camera_token)
        patch_tokens = patch_tokens + prior_depth_token
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        if self.enable_scale:
            scale_valid[:, 0] &= metric_sample_flag(
                pose_is_metric,
                B,
                depth.device,
            )
            scale_valid[:, 1] &= metric_sample_flag(
                depth_is_metric,
                B,
                depth.device,
            )

            with torch.autocast(
                device_type=depth.device.type,
                enabled=False,
            ):
                scale_token = self.scale_encoder(
                    scale_factors,
                    scale_valid,
                    scale_coverage,
                )

            scale_token = scale_token.to(dtype=tokens.dtype)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

        if pos is not None and self.patch_start_idx > 0:  # [FIX]  # if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        P_old = P
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for index in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos, index = index + 1, camera_prior_index = camera_prior_index,
                        pose_encoding=pose_encoding, register_shape = register_token.shape, P_old = P_old
                    )
                elif attn_type == "global":
                    if self.enable_scale:
                        (
                            tokens,
                            global_idx,
                            global_intermediates,
                            scale_token,
                        ) = self._process_global_attention_with_scale(
                            tokens=tokens,
                            scale_token=scale_token,
                            B=B,
                            S=S,
                            P=P,
                            C=C,
                            global_idx=global_idx,
                            pos=pos,
                        )
                    else:
                        (
                            tokens,
                            global_idx,
                            global_intermediates,
                        ) = self._process_global_attention(
                            tokens,
                            B,
                            S,
                            P,
                            C,
                            global_idx,
                            pos=pos,
                        )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        
        # return output_list, self.patch_start_idx, prior_pose_enc_full, prior_mask
        result = (
            output_list,
            self.patch_start_idx,
            prior_pose_enc_full,
            prior_mask,
        )

        if self.enable_scale:
            scale_info = {
                "token": scale_token,
                "valid": scale_valid.detach(),
                # read-only diagnostics; no head consumes them
                "factors": scale_factors.detach(),    # [B,2] = (a_C, a_D) actually used; 1.0 where absent
                "coverage": scale_coverage.detach(),  # [B,2] = (rho_C, rho_D)
            }
            return result + (scale_info,)

        return result
    
    @staticmethod
    def _check_prior_index(idx, S, name, need_first):
        idx = sorted(int(i) for i in (idx or []))
        if len(idx) != len(set(idx)) or any(i < 0 or i >= S for i in idx):
            raise ValueError(f"{name}={idx}: indices must be unique and in [0,{S})")
        if need_first and idx and idx[0] != 0:
            raise ValueError(f"{name}={idx}: frame 0 must carry a prior whenever any frame does "
                             "(the prior is normalized w.r.t. its first frame; the head's reference is frame 0)")
        return idx

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None, index=None, camera_prior_index=None,
                         pose_encoding=None, register_shape = None, P_old = None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):  # Restore the original shape condition.
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        K, _, _ = tokens.shape
        register_token = torch.zeros(register_shape, device=tokens.device, dtype=tokens.dtype).expand(B * S, -1, -1)
        if len(camera_prior_index) != 0:
            camera_prior_length = len(camera_prior_index)
            camera_idx_tensor = torch.tensor(camera_prior_index, device=tokens.device)
            prior_camera_token = self.pose_embeddings[index](pose_encoding).view(B * camera_prior_length, C).unsqueeze(1)
            camera_full = torch.zeros(K, 1, C, device=tokens.device, dtype=prior_camera_token.dtype)
            camera_rows = (torch.arange(B, device=tokens.device).unsqueeze(1) * S + camera_idx_tensor.unsqueeze(0)).reshape(-1)
            camera_full[camera_rows] = prior_camera_token.to(dtype=camera_full.dtype)
        else:
            camera_full = torch.zeros(K, 1, C, device=tokens.device, dtype=tokens.dtype)

        depth_injection= torch.zeros(K, P_old, C, device=tokens.device, dtype=tokens.dtype)

        camera_injection = self.camera_adapters[index](camera_full)
        injection_tokens = torch.cat([camera_injection, register_token, depth_injection], dim=1)

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            blk = self.frame_blocks[frame_idx]
            if self.use_checkpoint and self.training:
                tokens = checkpoint(
                    blk,
                    tokens,
                    pos=pos,
                    use_reentrant=False
                )
            else:
                tokens = blk(tokens, pos=pos,)
            tokens = tokens + injection_tokens
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention_with_scale(
        self,
        tokens,
        scale_token,
        B,
        S,
        P,
        C,
        global_idx,
        pos=None,
    ):
        """
        Append exactly ONE global scale token at the sequence tail.

        Geometry tokens: [B,S*P,C]
        Joined tokens:   [B,S*P+1,C]

        The returned geometry tokens exclude the scale token.
        """
        geometry_token_count = S * P
        tokens = tokens.reshape(B, geometry_token_count, C)

        joined_pos = None
        if pos is not None:
            geometry_pos = pos.reshape(
                B, geometry_token_count, 2
            )
            scale_pos = geometry_pos.new_zeros(B, 1, 2)

            joined_pos = torch.cat(
                [geometry_pos, scale_pos],
                dim=1,
            )

        intermediates = []

        for _ in range(self.aa_block_size):
            joined = torch.cat(
                [tokens, scale_token.to(tokens.dtype)],
                dim=1,
            )

            block = self.global_blocks[global_idx]

            if self.use_checkpoint and self.training:
                joined = checkpoint(
                    block,
                    joined,
                    pos=joined_pos,
                    use_reentrant=False,
                )
            else:
                joined = block(joined, pos=joined_pos)

            tokens = joined[:, :geometry_token_count, :].contiguous()
            scale_token = joined[:, geometry_token_count:, :].contiguous()

            global_idx += 1
            intermediates.append(tokens.reshape(B, S, P, C))

        return tokens, global_idx, intermediates, scale_token