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
        encoder_type: str = "flat",
        metadata_dim: int | None = None,
        spectrum_dim: int = 0,
    ) -> None:
        super().__init__()
        if encoder_type not in {"flat", "conv"}:
            raise ValueError(f"encoder_type must be 'flat' or 'conv', got {encoder_type!r}")
        self.encoder_type = encoder_type
        self.numeric_dim = numeric_dim
        self.metadata_dim = metadata_dim if metadata_dim is not None else numeric_dim - spectrum_dim
        self.spectrum_dim = int(spectrum_dim)

        if encoder_type == "flat":
            self.net = nn.Sequential(
                nn.Linear(numeric_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.SiLU(),
            )
            return

        if self.spectrum_dim <= 0:
            raise ValueError("Conv spectrum encoder requires spectrum_dim > 0")
        if self.metadata_dim <= 0 or self.metadata_dim + self.spectrum_dim != numeric_dim:
            raise ValueError(
                f"metadata_dim + spectrum_dim must equal numeric_dim, got "
                f"{self.metadata_dim} + {self.spectrum_dim} != {numeric_dim}"
            )

        spectrum_hidden_dim = max(hidden_dim // 2, 16)
        self.metadata_net = nn.Sequential(
            nn.Linear(self.metadata_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.spectrum_net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, spectrum_hidden_dim),
            nn.SiLU(),
        )
        self.combined_net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim + spectrum_hidden_dim, output_dim),
            nn.SiLU(),
        )

    def forward(self, numeric: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "flat":
            return self.net(numeric)

        metadata = numeric[:, : self.metadata_dim]
        spectrum = numeric[:, self.metadata_dim :]
        metadata_embedding = self.metadata_net(metadata)
        spectrum_embedding = self.spectrum_net(spectrum.unsqueeze(1))
        return self.combined_net(torch.cat([metadata_embedding, spectrum_embedding], dim=-1))


def _make_head(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.SiLU(),
        nn.Linear(hidden_dim // 2, output_dim),
    )


class SymmetricMixNet(nn.Module):
    """Predict 1:1 mixed Lab/spectrum with exact A/B permutation symmetry."""

    def __init__(
        self,
        numeric_dim: int = 7,
        pigment_hidden_dim: int = 64,
        pigment_output_dim: int = 64,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
        output_dim: int = 3,
        head_type: str = "split",
        pigment_encoder_type: str = "flat",
        metadata_dim: int | None = None,
        spectrum_dim: int = 0,
    ) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError(f"output_dim must be > 0, got {output_dim}")
        if head_type not in {"split", "single", "spectrum"}:
            raise ValueError(f"head_type must be 'split', 'single' or 'spectrum', got {head_type!r}")
        if head_type in {"split", "single"} and output_dim < 3:
            raise ValueError(f"output_dim must be >= 3 for {head_type!r} head, got {output_dim}")

        self.output_dim = output_dim
        self.spectrum_output_dim = output_dim if head_type == "spectrum" else output_dim - 3
        self.head_type = head_type
        self.pigment_encoder_type = pigment_encoder_type
        self.encoder = PigmentEncoder(
            numeric_dim=numeric_dim,
            hidden_dim=pigment_hidden_dim,
            output_dim=pigment_output_dim,
            dropout=dropout,
            encoder_type=pigment_encoder_type,
            metadata_dim=metadata_dim,
            spectrum_dim=spectrum_dim,
        )
        pair_dim = pigment_output_dim * 3
        if head_type == "single":
            self.head = _make_head(pair_dim, pair_hidden_dim, output_dim, dropout)
        elif head_type == "spectrum":
            self.spectrum_head = _make_head(pair_dim, pair_hidden_dim, output_dim, dropout)
        else:
            self.lab_head = _make_head(pair_dim, pair_hidden_dim, 3, dropout)
            self.spectrum_head = (
                _make_head(pair_dim, pair_hidden_dim, self.spectrum_output_dim, dropout)
                if self.spectrum_output_dim > 0
                else None
            )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = batch["numeric"]
        h1 = self.encoder(numeric[:, 0])
        h2 = self.encoder(numeric[:, 1])

        pair = torch.cat([(h1 + h2) * 0.5, torch.abs(h1 - h2), h1 * h2], dim=-1)
        if self.head_type == "single":
            return self.head(pair)
        if self.head_type == "spectrum":
            return self.spectrum_head(pair)

        lab = self.lab_head(pair)
        if self.spectrum_head is None:
            return lab
        spectrum = self.spectrum_head(pair)
        return torch.cat([lab, spectrum], dim=-1)
