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



class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResidualPigmentEncoder(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 64,
        dropout: float = 0.05,
        residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(numeric_dim, hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(residual_blocks)])
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim), nn.SiLU())

    def forward(self, numeric: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(numeric)))


def _make_residual_head(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
    residual_blocks: int = 2,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        *[ResidualBlock(hidden_dim, dropout) for _ in range(residual_blocks)],
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, output_dim),
    )


class ResidualSymmetricMixNet(nn.Module):
    """Symmetric twin MLP with residual blocks in the shared pigment tower and prediction heads."""

    def __init__(
        self,
        numeric_dim: int = 7,
        pigment_hidden_dim: int = 64,
        pigment_output_dim: int = 64,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
        output_dim: int = 3,
        head_type: str = "split",
        residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError(f"output_dim must be > 0, got {output_dim}")
        if head_type not in {"split", "single", "spectrum"}:
            raise ValueError(f"head_type must be 'split', 'single' or 'spectrum', got {head_type!r}")
        if head_type in {"split", "single"} and output_dim < 3:
            raise ValueError(f"output_dim must be >= 3 for {head_type!r} head, got {output_dim}")
        if residual_blocks < 0:
            raise ValueError(f"residual_blocks must be >= 0, got {residual_blocks}")

        self.output_dim = output_dim
        self.spectrum_output_dim = output_dim if head_type == "spectrum" else output_dim - 3
        self.head_type = head_type
        self.pigment_encoder_type = "residual-flat"
        self.residual_blocks = residual_blocks
        self.encoder = ResidualPigmentEncoder(
            numeric_dim=numeric_dim,
            hidden_dim=pigment_hidden_dim,
            output_dim=pigment_output_dim,
            dropout=dropout,
            residual_blocks=residual_blocks,
        )
        pair_dim = pigment_output_dim * 3
        if head_type == "single":
            self.head = _make_residual_head(pair_dim, pair_hidden_dim, output_dim, dropout, residual_blocks)
        elif head_type == "spectrum":
            self.spectrum_head = _make_residual_head(pair_dim, pair_hidden_dim, output_dim, dropout, residual_blocks)
        else:
            self.lab_head = _make_residual_head(pair_dim, pair_hidden_dim, 3, dropout, residual_blocks)
            self.spectrum_head = (
                _make_residual_head(pair_dim, pair_hidden_dim, self.spectrum_output_dim, dropout, residual_blocks)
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



class DeltaSymmetricMixNet(nn.Module):
    """Symmetric twin MLP that predicts Lab residuals with raw-feature skip fusion."""

    def __init__(
        self,
        numeric_dim: int = 7,
        pigment_hidden_dim: int = 64,
        pigment_output_dim: int = 64,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
        output_dim: int = 3,
        encoder_type: str = "flat",
        metadata_dim: int | None = None,
        spectrum_dim: int = 0,
    ) -> None:
        super().__init__()
        if output_dim != 3:
            raise ValueError("DeltaSymmetricMixNet currently supports Lab-only output_dim=3")
        self.output_dim = output_dim
        self.head_type = "split"
        self.pigment_encoder_type = encoder_type
        self.encoder = PigmentEncoder(
            numeric_dim=numeric_dim,
            hidden_dim=pigment_hidden_dim,
            output_dim=pigment_output_dim,
            dropout=dropout,
            encoder_type=encoder_type,
            metadata_dim=metadata_dim,
            spectrum_dim=spectrum_dim,
        )
        pair_dim = pigment_output_dim * 3 + numeric_dim * 2
        self.delta_lab_head = _make_head(pair_dim, pair_hidden_dim, 3, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = batch["numeric"]
        x1 = numeric[:, 0]
        x2 = numeric[:, 1]
        h1 = self.encoder(x1)
        h2 = self.encoder(x2)
        pair = torch.cat(
            [
                (h1 + h2) * 0.5,
                torch.abs(h1 - h2),
                h1 * h2,
                (x1 + x2) * 0.5,
                torch.abs(x1 - x2),
            ],
            dim=-1,
        )
        return self.delta_lab_head(pair)

class ConcatMixMLP(nn.Module):
    """Plain baseline: flatten A/B pigment features and predict directly with one MLP."""

    def __init__(
        self,
        numeric_dim: int = 7,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.net = _make_head(numeric_dim * 2, pair_hidden_dim, output_dim, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = batch["numeric"]
        pair = numeric.flatten(start_dim=1)
        return self.net(pair)


class SpectrumConcatMLP(nn.Module):
    """Predict mixed spectrum from concatenated source spectra only."""

    def __init__(
        self,
        spectrum_dim: int,
        pair_hidden_dim: int = 128,
        dropout: float = 0.05,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if spectrum_dim <= 0:
            raise ValueError(f"spectrum_dim must be > 0, got {spectrum_dim}")
        self.spectrum_dim = int(spectrum_dim)
        self.output_dim = int(output_dim) if output_dim is not None else int(spectrum_dim)
        self.head_type = "spectrum"
        self.net = _make_head(self.spectrum_dim * 2, pair_hidden_dim, self.output_dim, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = batch["numeric"]
        spectrum_a = numeric[:, 0, -self.spectrum_dim :]
        spectrum_b = numeric[:, 1, -self.spectrum_dim :]
        return self.net(torch.cat([spectrum_a, spectrum_b], dim=-1))

