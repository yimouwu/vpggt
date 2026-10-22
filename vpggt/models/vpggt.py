import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from vpggt.models.vpggt_aggregator import ZeroAggregator
from vpggt.heads.camera_head import CameraHead
from vpggt.heads.dpt_head import DPTHead
from vpggt.heads.scale_head import ScaleHead


class VPGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        cam_drop_prob=0.1,
        depth_drop_prob=0.1,
        enable_camera=True,
        enable_depth=True,
        enable_point=True,
        use_prior_init=False,
        enable_checkpoint=True,
        enable_scale=False,
    ):
        super().__init__()

        self.enable_scale = bool(enable_scale)

        self.aggregator = ZeroAggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            pose_hidden_dim=9,
            cam_drop_prob=cam_drop_prob,
            depth_drop_prob=depth_drop_prob,
            enable_checkpoint=enable_checkpoint,
            enable_scale=enable_scale,
        )

        self.camera_head = (
            CameraHead(
                dim_in=2 * embed_dim,
                use_prior_init=use_prior_init,
            )
            if enable_camera else None
        )

        self.point_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=4,
                activation="inv_log",
                conf_activation="expp1",
            )
            if enable_point else None
        )

        self.depth_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
            )
            if enable_depth else None
        )

        self.scale_head = (
            ScaleHead(dim_in=embed_dim)
            if enable_scale else None
        )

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

    def _prepare_inputs(
        self,
        images,
        extrinsics,
        intrinsics,
        depth,
        mask,
    ):
        if images.ndim == 4:
            images = images.unsqueeze(0)

            if extrinsics is not None and extrinsics.ndim == 3:
                extrinsics = extrinsics.unsqueeze(0)

            if intrinsics is not None and intrinsics.ndim == 3:
                intrinsics = intrinsics.unsqueeze(0)

            if depth is not None and depth.ndim in (3, 4):
                depth = depth.unsqueeze(0)

            if mask is not None and mask.ndim == 3:
                mask = mask.unsqueeze(0)

        if images.ndim != 5:
            raise ValueError("images must have shape [B,S,3,H,W]")

        B, S, channels, H, W = images.shape
        if channels != 3:
            raise ValueError("Expected RGB images")

        if extrinsics is not None:
            extrinsics = extrinsics.to(images.device)

            if extrinsics.shape[-2:] == (4, 4):
                extrinsics = extrinsics[..., :3, :]

            if extrinsics.shape != (B, S, 3, 4):
                raise ValueError("Invalid extrinsics shape")

        if intrinsics is not None:
            intrinsics = intrinsics.to(images.device)

            if intrinsics.shape != (B, S, 3, 3):
                raise ValueError("Invalid intrinsics shape")

        if depth is None:
            depth, mask = self._empty_depth(images)
        else:
            depth = depth.to(images.device)

            if depth.ndim == 4:
                depth = depth.unsqueeze(-1)

            if depth.shape != (B, S, H, W, 1):
                raise ValueError(
                    f"Invalid depth shape: {tuple(depth.shape)}"
                )

            if mask is None:
                mask = (
                    torch.isfinite(depth[..., 0])
                    & (depth[..., 0] > 0)
                )
            else:
                mask = mask.to(images.device)

            if mask.shape != (B, S, H, W):
                raise ValueError(
                    f"Invalid mask shape: {tuple(mask.shape)}"
                )

            if self.enable_scale:
                depth = depth.float()
                valid = (
                    (mask > 0)
                    & torch.isfinite(depth[..., 0])
                    & (depth[..., 0] > 0)
                )
                depth = torch.where(
                    valid[..., None],
                    depth,
                    torch.zeros_like(depth),
                )
                mask = valid

        return images, extrinsics, intrinsics, depth, mask

    def _finish(
        self,
        aggregation_result,
        images,
        num_iterations,
    ):
        (
            aggregated_tokens_list,
            patch_start_idx,
            prior_pose_enc,
            prior_mask,
        ) = aggregation_result[:4]

        predictions = self._heads(
            aggregated_tokens_list,
            patch_start_idx,
            prior_pose_enc,
            prior_mask,
            images,
            num_iterations,
        )

        if self.enable_scale:
            scale_info = aggregation_result[4]

            with torch.autocast(
                device_type=images.device.type,
                enabled=False,
            ):
                log_scale = self.scale_head(
                    scale_info["token"].float()
                )

                predictions["scale_log"] = log_scale
                predictions["metric_scaling_factor"] = log_scale.exp()
                predictions["scale_prior_valid"] = scale_info["valid"]
                for key in ("factors", "coverage"):
                    if key in scale_info:
                        predictions[f"scale_prior_{key}"] = scale_info[key]

        return predictions

    @staticmethod
    def to_metric(predictions):
        """
        Return a new dictionary containing metric geometry.

        Input must be the ORIGINAL unscaled model output.
        Do not apply this conversion twice.
        """
        if "metric_scaling_factor" not in predictions:
            raise KeyError("No metric scaling factor in predictions")

        scale = predictions["metric_scaling_factor"]
        result = dict(predictions)

        def scale_pose(pose):
            multiplier = scale.to(pose.dtype).reshape(-1, 1, 1)
            return torch.cat(
                [
                    pose[..., :3] * multiplier,
                    pose[..., 3:],
                ],
                dim=-1,
            )

        if "pose_enc" in predictions:
            result["pose_enc"] = scale_pose(predictions["pose_enc"])

        if "pose_enc_list" in predictions:
            result["pose_enc_list"] = [
                scale_pose(pose)
                for pose in predictions["pose_enc_list"]
            ]

        for key in ("depth", "world_points"):
            if key in predictions:
                value = predictions[key]
                multiplier = scale.to(value.dtype).reshape(
                    value.shape[0],
                    *([1] * (value.ndim - 1)),
                )
                result[key] = value * multiplier

        return result

    def forward(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
        num_iterations: int = 4,
        pose_is_metric=False,
        depth_is_metric=False,
    ):
        (
            images,
            extrinsics,
            intrinsics,
            depth,
            mask,
        ) = self._prepare_inputs(
            images, extrinsics, intrinsics, depth, mask
        )

        aggregation_result = self.aggregator(
            images=images,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depth=depth,
            mask=mask,
            pose_is_metric=pose_is_metric,
            depth_is_metric=depth_is_metric,
        )

        return self._finish(
            aggregation_result,
            images,
            num_iterations,
        )

    def inference(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        depth: torch.Tensor = None,
        mask: torch.Tensor = None,
        depth_prior_index: list = None,
        camera_prior_index: list = None,
        num_iterations: int = 4,
        pose_is_metric=False,
        depth_is_metric=False,
    ):
        (
            images,
            extrinsics,
            intrinsics,
            depth,
            mask,
        ) = self._prepare_inputs(
            images, extrinsics, intrinsics, depth, mask
        )

        aggregation_result = self.aggregator.inference(
            images=images,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depth=depth,
            mask=mask,
            depth_prior_index=(
                [] if depth_prior_index is None else depth_prior_index
            ),
            camera_prior_index=(
                [] if camera_prior_index is None else camera_prior_index
            ),
            pose_is_metric=pose_is_metric,
            depth_is_metric=depth_is_metric,
        )

        return self._finish(
            aggregation_result,
            images,
            num_iterations,
        )