from __future__ import annotations

import torch
from torch import nn


class PigmentEncoder(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 64,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(numeric_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.SiLU(),
        )

    def forward(self, numeric: torch.Tensor) -> torch.Tensor:
        return self.net(numeric)


class SymmetricMixNet(nn.Module):
    """Predict 1:1 mixed Lab with exact A/B permutation symmetry."""

    def __init__(
        self,
        numeric_dim: int = 7,
        pigment_hidden_dim: int = 64,
        pigment_output_dim: int = 64,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = PigmentEncoder(
            numeric_dim=numeric_dim,
            hidden_dim=pigment_hidden_dim,
            output_dim=pigment_output_dim,
            dropout=dropout,
        )
        pair_dim = pigment_output_dim * 3
        self.head = nn.Sequential(
            nn.Linear(pair_dim, pair_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, pair_hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(pair_hidden_dim // 2, 3),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = batch["numeric"]
        h1 = self.encoder(numeric[:, 0])
        h2 = self.encoder(numeric[:, 1])

        pair = torch.cat([(h1 + h2) * 0.5, torch.abs(h1 - h2), h1 * h2], dim=-1)
        return self.head(pair)
