# [VPGGT+ S] Metric-scale readout head (Stage S). New file.
import torch
import torch.nn as nn

from vpggt.layers import Mlp


class ScaleHead(nn.Module):
    """log(alpha) readout, alpha = metres per unit of the model gauge (VGGT normalization).

    Epistemic status: a VISION PRIOR (typical object sizes / camera heights), not a measurement.
    It is consulted only when no metric prior is present; a metric pose prior (>=2 anchored
    frames) or a metric depth prior (>=1 frame) yields alpha in closed form and is preferred
    (see eval.metric_readout).

    Reads the special tokens of the last aggregator layer (camera + register, frame+global
    concat = 2C): they exist in VGGT, take part in every attention layer, and no other head
    consumes the registers, so no token is added to the pretrained sequence. Input DETACHED:
    the head never shapes the backbone, which keeps the pose ablation (C1/C2) confound-free
    and lets it be trained post hoc on a frozen winner. Zero-init last layer -> alpha = 1.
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
        spec = tok[:, :, :patch_start_idx].float()             # camera + register tokens [B,S,1+R,2C]   # [v3.2~] was: tok[:, :, 1:patch_start_idx]
        x = self.norm(spec.mean(dim=(1, 2)))                   # scene-level pooling over frames and special tokens
        return self.mlp(x).squeeze(-1)                         # [B] log alpha