import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vpggt.models.vpggt_aggregator import ZeroAggregator
from vpggt.heads.camera_head import CameraHead
from vpggt.heads.dpt_head import DPTHead
from vpggt.heads.scale_head import ScaleHead


class VPGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, cam_drop_prob=0.1, depth_drop_prob=0.1,
                 enable_camera=True, enable_depth=True, enable_point=True,
                 use_prior_init=False, use_global_inject=False, enable_checkpoint=True,
                 anchor_gate=1.0, gate_trainable=False,
                 use_innov_cond=False, use_innov_gate=False):
        super().__init__()

        self.aggregator = ZeroAggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
                                         pose_hidden_dim=9, cam_drop_prob=cam_drop_prob,
                                         depth_drop_prob=depth_drop_prob,
                                         use_global_inject=use_global_inject,
                                         enable_checkpoint=enable_checkpoint)
        self.camera_head = CameraHead(dim_in=2 * embed_dim, use_prior_init=use_prior_init,
                                      anchor_gate=anchor_gate, gate_trainable=gate_trainable,
                                      use_innov_cond=use_innov_cond,
                                      use_innov_gate=use_innov_gate) if enable_camera else None
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1") if enable_depth else None

    def forward(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
    ):

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask = self.aggregator(images = images, 
                                                                  extrinsics = extrinsics, 
                                                                  intrinsics = intrinsics,
                                                                  depth = depth,
                                                                  mask = mask,)
                            
        B, S, C_in, H, W = images.shape
        predictions = {}
        
        with torch.amp.autocast('cuda', enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list, prior_pose_enc=prior_pose_enc, prior_mask=prior_mask)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf


        predictions["images"] = images  # store the images for visualization during inference

        return predictions
    
    
    def inference(self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
        depth_prior_index: list = None,
        camera_prior_index: list = None,
    ):
        
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask = self.aggregator.inference(images = images, 
                                                                            extrinsics = extrinsics, 
                                                                            intrinsics = intrinsics,
                                                                            depth = depth,
                                                                            mask = mask,
                                                                            depth_prior_index = depth_prior_index,
                                                                            camera_prior_index = camera_prior_index)
        
        B, S, C_in, H, W = images.shape
        predictions = {}

        with torch.amp.autocast('cuda', enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list, prior_pose_enc=prior_pose_enc, prior_mask=prior_mask)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf


        predictions["images"] = images  # store the images for visualization during inference

        return predictions