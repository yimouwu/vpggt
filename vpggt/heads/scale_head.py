# [VPGGT+ S] Metric-scale readout head (Stage S). New file.
import torch
import torch.nn as nn

from vpggt.layers import Mlp


class ScaleHead(nn.Module):
    """log(alpha) readout, alpha = metres per unit of the model gauge (VGGT normalization).

    Reads the REGISTER tokens of the last aggregator layer (frame+global concat, 2C). They
    already exist in VGGT, take part in every attention layer, and are consumed by no other
    head, so no new token is added to the pretrained sequence. The input is DETACHED: the
    head is a pure readout and never shapes the backbone, which keeps the pose/depth
    ablation confound-free and lets the head be trained post hoc on a frozen model.
    Zero-init last layer -> alpha = 1 at initialization.
    Used only when no metric prior is present; with a metric pose prior (>=2 frames) or a
    metric depth prior (>=1 frame) the closed-form alpha is exact and preferred (see eval).
    """

    def __init__(self, dim_in: int = 2048, hidden: int = 512, detach: bool = True):
        super().__init__()
        self.detach = detach
        self.norm = nn.LayerNorm(dim_in)
        self.mlp = Mlp(in_features=dim_in, hidden_features=hidden, out_features=1, drop=0)
        nn.init.zeros_(self.mlp.fc2.weight)
        nn.init.zeros_(self.mlp.fc2.bias)

    def forward(self, aggregated_tokens_list: list, patch_start_idx: int) -> torch.Tensor:
        tok = aggregated_tokens_list[-1]                       # [B,S,P,2C]
        if self.detach:
            tok = tok.detach()
        reg = tok[:, :, 1:patch_start_idx].float()             # register tokens [B,S,R,2C]
        x = self.norm(reg.mean(dim=(1, 2)))                    # scene-level pooling over frames and registers
        return self.mlp(x).squeeze(-1)                         # [B] log alpha