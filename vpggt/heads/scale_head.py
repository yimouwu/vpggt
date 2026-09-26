import torch
import torch.nn as nn


def metric_sample_flag(value, batch_size, device):
    """Accept a scalar flag or one metric-unit flag per sample."""
    if value is None:
        value = False

    flag = torch.as_tensor(
        value,
        dtype=torch.bool,
        device=device,
    )

    if flag.numel() == 1:
        return flag.reshape(1).expand(batch_size)

    if flag.numel() != batch_size:
        raise ValueError(
            "Expected one metric flag or one flag per batch sample; "
            f"got shape={tuple(flag.shape)}, batch_size={batch_size}"
        )

    return flag.reshape(batch_size)


class ScaleEncoder(nn.Module):
    """
    Optional pose/depth scale inputs -> one global scale token.

    Slot order:
        0: pose normalization factor
        1: depth normalization factor

    The final conditioning projection is zero-initialized.
    Missing slots are represented by learnable embeddings.
    """

    def __init__(self, dim=1024, hidden_dim=128):
        super().__init__()

        self.token = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.trunc_normal_(self.token, std=0.02)

        self.value_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
        )

        self.placeholder = nn.Parameter(
            torch.empty(1, 2, hidden_dim)
        )
        nn.init.trunc_normal_(self.placeholder, std=0.02)

        # Fixed slot order distinguishes pose from depth.
        # Two explicit availability bits distinguish missing values from
        # valid scale factors whose logarithm happens to be zero.
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, factors, valid, coverage):
        B = factors.shape[0]

        factors = factors.detach().float()
        valid = valid.detach().bool()
        coverage = coverage.detach().float()

        valid = (
            valid
            & torch.isfinite(factors)
            & (factors > 0)
        )

        safe_factors = torch.where(
            valid,
            factors,
            torch.ones_like(factors),
        )

        records = torch.stack(
            [safe_factors.log(), coverage],
            dim=-1,
        )  # [B,2,2]

        observed_embeddings = self.value_encoder(records)

        slot_embeddings = torch.where(
            valid[..., None],
            observed_embeddings,
            self.placeholder.expand(B, -1, -1),
        )

        fused_input = torch.cat(
            [
                slot_embeddings.flatten(1),
                valid.float(),
            ],
            dim=-1,
        )

        injection = self.fusion(fused_input)[:, None, :]
        return self.token.expand(B, -1, -1) + injection


class ScaleHead(nn.Module):
    """Read one final global token and return one log scale per sample."""

    def __init__(self, dim_in=1024, hidden_dim=196):
        super().__init__()

        self.norm = nn.LayerNorm(dim_in, eps=1e-6)

        self.readout = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Start near scale=1 without blocking all upstream gradients.
        nn.init.normal_(self.readout[-1].weight, std=1e-3)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, token):
        features = self.norm(token[:, 0].float())
        return self.readout(features).squeeze(-1)