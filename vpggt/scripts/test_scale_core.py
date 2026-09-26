import math

import torch
import torch.nn as nn

from vpggt.heads.scale_head import ScaleEncoder, ScaleHead
from vpggt.models.vpggt_aggregator import ZeroAggregator
from vpggt.loss import build_scale_target, compute_scale_loss


def test_zero_init_and_missing_inputs():
    torch.manual_seed(1)

    encoder = ScaleEncoder(dim=32, hidden_dim=16)
    head = ScaleHead(dim_in=32, hidden_dim=16)

    factors = torch.tensor([
        [0.2, 4.0],
        [0.0, 2.0],
        [0.1, 0.0],
        [0.0, 0.0],
    ])

    valid = torch.tensor([
        [True, True],
        [False, True],
        [True, False],
        [False, False],
    ])

    coverage = torch.tensor([
        [0.5, 0.8],
        [0.0, 0.5],
        [0.5, 0.0],
        [0.0, 0.0],
    ])

    token = encoder(factors, valid, coverage)

    torch.testing.assert_close(
        token,
        encoder.token.expand(4, -1, -1),
        rtol=0,
        atol=0,
    )

    log_scale = head(token)

    assert log_scale.shape == (4,)
    assert torch.isfinite(log_scale).all()
    assert (log_scale.exp() > 0).all()

    token.square().sum().backward()

    gradient = encoder.fusion[-1].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


class TailProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_shape = None
        self.last_pos = None

    def forward(self, tokens, pos=None):
        self.last_shape = tuple(tokens.shape)
        self.last_pos = None if pos is None else pos.detach().clone()

        # Only change the last token so routing can be checked exactly.
        return torch.cat(
            [tokens[:, :-1], tokens[:, -1:] + 1.0],
            dim=1,
        )


def test_global_tail_routing():
    aggregator = ZeroAggregator.__new__(ZeroAggregator)
    nn.Module.__init__(aggregator)

    aggregator.aa_block_size = 2
    aggregator.use_checkpoint = False
    aggregator.global_blocks = nn.ModuleList([
        TailProbe(),
        TailProbe(),
    ])

    B, S, P, C = 2, 3, 5, 8

    geometry = torch.randn(B * S, P, C)
    scale_token = torch.randn(B, 1, C)

    positions = torch.arange(
        B * S * P * 2,
        dtype=torch.long,
    ).reshape(B * S, P, 2)

    (
        geometry_out,
        next_index,
        intermediates,
        scale_out,
    ) = aggregator._process_global_attention_with_scale(
        tokens=geometry,
        scale_token=scale_token,
        B=B,
        S=S,
        P=P,
        C=C,
        global_idx=0,
        pos=positions,
    )

    assert next_index == 2
    assert len(intermediates) == 2

    torch.testing.assert_close(
        geometry_out,
        geometry.reshape(B, S * P, C),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        scale_out,
        scale_token + 2.0,
        rtol=0,
        atol=0,
    )

    for block in aggregator.global_blocks:
        assert block.last_shape == (B, S * P + 1, C)

        torch.testing.assert_close(
            block.last_pos[:, :-1],
            positions.reshape(B, S * P, 2),
        )
        assert torch.equal(
            block.last_pos[:, -1],
            torch.zeros(B, 2, dtype=torch.long),
        )


def test_scale_target_and_detach():
    B, S, H, W = 2, 3, 8, 8

    depth_prediction = torch.full(
        (B, S, H, W, 1),
        2.0,
        requires_grad=True,
    )

    pose_values = torch.zeros(B, S, 9)
    pose_values[..., 6] = 1.0
    pose_values[:, :, 0] = torch.tensor([0.0, -0.1, -0.2])
    pose_prediction = pose_values.requires_grad_()

    scales = torch.tensor([2.0, 4.0])

    metric_extrinsic = torch.zeros(B, S, 3, 4)
    metric_extrinsic[..., :3, :3] = torch.eye(3)
    metric_extrinsic[..., :3, 3] = (
        pose_prediction.detach()[..., :3]
        * scales[:, None, None]
    )

    metric_depth = (
        depth_prediction.detach()[..., 0]
        * scales[:, None, None, None]
    )

    predicted_log_scale = torch.zeros(B, requires_grad=True)

    predictions = {
        "scale_log": predicted_log_scale,
        "depth": depth_prediction,
        "pose_enc": pose_prediction,
    }

    batch = {
        "images": torch.zeros(B, S, 3, H, W),
        "metric_depth": metric_depth,
        "metric_extrinsic": metric_extrinsic,
        "metric_valid_mask": torch.ones(
            B, S, H, W, dtype=torch.bool
        ),
        "metric_scale_valid": True,
    }

    target = build_scale_target(
        predictions,
        batch,
        min_depth_pixels=1,
    )

    torch.testing.assert_close(
        target["target_log"],
        scales.log(),
    )
    assert target["valid"].all()
    assert not target["target_log"].requires_grad

    losses = compute_scale_loss(
        predictions,
        batch,
        min_depth_pixels=1,
    )

    torch.testing.assert_close(
        losses["scale_depth_pose_gap"],
        torch.zeros(()),
        atol=1e-5,
        rtol=0,
    )

    losses["loss_scale"].backward()

    assert predicted_log_scale.grad is not None
    assert torch.isfinite(predicted_log_scale.grad).all()
    assert depth_prediction.grad is None
    assert pose_prediction.grad is None

    batch["metric_scale_valid"] = False
    skipped = compute_scale_loss(
        predictions,
        batch,
        min_depth_pixels=1,
    )

    torch.testing.assert_close(
        skipped["loss_scale"],
        torch.zeros(()),
    )

    assert abs(scales[0].log().item() - math.log(2.0)) < 1e-6


if __name__ == "__main__":
    test_zero_init_and_missing_inputs()
    test_global_tail_routing()
    test_scale_target_and_detach()
    print("New scale-module core tests passed.")