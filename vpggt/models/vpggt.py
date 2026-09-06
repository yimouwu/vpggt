import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vpggt.models.vpggt_aggregator import ZeroAggregator
from vpggt.heads.camera_head import CameraHead
from vpggt.heads.dpt_head import DPTHead
# from vpggt.heads.scale_head import ScaleHead


class VPGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, cam_drop_prob=0.1, depth_drop_prob=0.1,
                 enable_camera=True, enable_depth=True, enable_point=True,
                 use_prior_init=False, enable_checkpoint=True):
        super().__init__()

        self.aggregator = ZeroAggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
                                         pose_hidden_dim=9, cam_drop_prob=cam_drop_prob, depth_drop_prob=depth_drop_prob,
                                         enable_checkpoint=enable_checkpoint)
        self.camera_head = CameraHead(dim_in=2 * embed_dim, use_prior_init=use_prior_init) if enable_camera else None
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if enable_point else None
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1") if enable_depth else None
        # self.scale_head = ScaleHead(dim_in=2 * embed_dim) if enable_scale else None

    @staticmethod
    def _empty_depth(images):                                                                   # [v3.4+] image-only calls need no depth tensors
        B, S, _, H, W = images.shape
        return torch.zeros(B, S, H, W, 1, device=images.device), torch.zeros(B, S, H, W, device=images.device)

    def _heads(self, aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask, images, num_iterations):
        predictions = {}
        with torch.amp.autocast('cuda', enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list, num_iterations=num_iterations,
                                                 prior_pose_enc=prior_pose_enc, prior_mask=prior_mask)
                predictions["pose_enc"] = pose_enc_list[-1]
                predictions["pose_enc_list"] = pose_enc_list
            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)
                predictions["depth"], predictions["depth_conf"] = depth, depth_conf
            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)
                predictions["world_points"], predictions["world_points_conf"] = pts3d, pts3d_conf
        predictions["images"] = images
        return predictions

    def forward(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
        num_iterations: int = 4,
    ):

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if depth is None:
            depth, mask = self._empty_depth(images)
        aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask = self.aggregator(
            images=images, extrinsics=extrinsics, intrinsics=intrinsics, depth=depth, mask=mask)
        return self._heads(aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask, images, num_iterations)

    def inference(self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
        depth_prior_index: list = None,
        camera_prior_index: list = None,
        num_iterations: int = 4,
    ):
        
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if depth is None:
            depth, mask = self._empty_depth(images)
        aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask = self.aggregator.inference(
            images=images, extrinsics=extrinsics, intrinsics=intrinsics, depth=depth, mask=mask,
            depth_prior_index=depth_prior_index or [], camera_prior_index=camera_prior_index or [])
        return self._heads(aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask, images, num_iterations)