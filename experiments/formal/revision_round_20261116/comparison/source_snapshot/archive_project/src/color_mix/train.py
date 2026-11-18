from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .data import build_feature_encoder, load_mix_records, make_loader, split_by_pair
from .features import StandardScaler
from .model import ConcatMixMLP, DeltaSymmetricMixNet, ResidualSymmetricMixNet, SpectrumConcatMLP, SymmetricMixNet
from .spectrum_lab import lab_whitepoint_xyz, reflectance_to_lab, resample_spectrum_for_lab, xyz_basis_matrix


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def delta_e76(pred_lab: np.ndarray, true_lab: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred_lab - true_lab, axis=-1)


def resolve_output_mode(args: argparse.Namespace) -> str:
    if args.output_mode:
        return args.output_mode
    return "lab-spectrum" if args.predict_spectrum else "lab"


def mode_uses_target_spectrum(output_mode: str) -> bool:
    return output_mode in {"lab-spectrum", "spectrum"}


def mode_uses_lab_features(output_mode: str) -> bool:
    return output_mode != "spectrum"


def spectra_to_lab(
    wavelengths: list[float],
    spectra: np.ndarray,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
) -> np.ndarray:
    lab_values = []
    for spectrum in spectra:
        lab_wavelengths, lab_spectrum = resample_spectrum_for_lab(wavelengths, spectrum)
        lab_values.append(
            reflectance_to_lab(lab_wavelengths, lab_spectrum, illuminant=illuminant, observer=observer)
        )
    return np.stack(lab_values, axis=0).astype(np.float32)


def torch_xyz_to_lab(xyz: torch.Tensor, whitepoint_xyz: torch.Tensor) -> torch.Tensor:
    epsilon = 216 / 24389
    kappa = 24389 / 27
    ratio = xyz / whitepoint_xyz.clamp_min(1e-8)
    f = torch.where(
        ratio > epsilon,
        ratio.clamp_min(epsilon).pow(1 / 3),
        (kappa * ratio + 16) / 116,
    )
    return torch.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        dim=-1,
    )


class DifferentiableSpectrumToLab(nn.Module):
    def __init__(
        self,
        wavelengths: list[float],
        spectrum_scaler: StandardScaler,
        target_scaler: StandardScaler,
        illuminant: str = "D65",
        observer: str = "CIE 1931 2 Degree Standard Observer",
    ) -> None:
        super().__init__()
        basis = xyz_basis_matrix(wavelengths, illuminant=illuminant, observer=observer)
        whitepoint = lab_whitepoint_xyz(illuminant=illuminant, observer=observer)
        self.register_buffer("xyz_basis", torch.tensor(basis, dtype=torch.float32))
        self.register_buffer("whitepoint_xyz", torch.tensor(whitepoint, dtype=torch.float32))
        self.register_buffer("spectrum_mean", torch.tensor(spectrum_scaler.mean, dtype=torch.float32))
        self.register_buffer("spectrum_std", torch.tensor(spectrum_scaler.std, dtype=torch.float32))
        self.register_buffer("lab_mean", torch.tensor(target_scaler.mean, dtype=torch.float32))
        self.register_buffer("lab_std", torch.tensor(target_scaler.std, dtype=torch.float32))

    def forward(self, spectrum_norm: torch.Tensor) -> torch.Tensor:
        spectrum_percent = spectrum_norm * self.spectrum_std + self.spectrum_mean
        reflectance = torch.clamp(spectrum_percent / 100.0, min=0.0)
        xyz = reflectance @ self.xyz_basis
        lab = torch_xyz_to_lab(xyz / 100.0, self.whitepoint_xyz)
        return (lab - self.lab_mean) / self.lab_std


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    target_scaler: StandardScaler,
    device: torch.device,
    spectrum_scaler: StandardScaler | None = None,
    spectrum_loss_weight: float = 0.1,
    spectrum_smoothness_loss_weight: float = 0.0,
    lab_from_spectrum_loss_weight: float = 0.0,
    spectrum_to_lab: DifferentiableSpectrumToLab | None = None,
    output_mode: str = "lab",
    lab_target_mode: str = "direct",
    target_spectrum_wavelengths: list[float] | None = None,
    spectrum_lab_illuminant: str = "D65",
    spectrum_lab_observer: str = "CIE 1931 2 Degree Standard Observer",
) -> dict[str, float]:
    model.eval()
    pred_lab_batches: list[np.ndarray] = []
    target_lab_batches: list[np.ndarray] = []
    baseline_lab_batches: list[np.ndarray] = []
    target_lab_raw_batches: list[np.ndarray] = []
    pred_spectrum_batches: list[np.ndarray] = []
    target_spectrum_batches: list[np.ndarray] = []
    total_lab_loss = 0.0
    total_spectrum_loss = 0.0
    total_smoothness_loss = 0.0
    total_lab_from_spectrum_loss = 0.0
    lab_count = 0
    spectrum_count = 0
    smoothness_count = 0
    lab_from_spectrum_count = 0
    criterion = nn.MSELoss(reduction="sum")
    uses_spectrum_target = mode_uses_target_spectrum(output_mode)

    for batch in loader:
        batch = move_batch(batch, device)
        pred = model(batch)

        if output_mode in {"lab", "lab-spectrum"}:
            pred_lab = pred[:, :3]
            lab_loss = criterion(pred_lab, batch["target"])
            total_lab_loss += float(lab_loss.item())
            lab_count += batch["target"].numel()
            pred_lab_batches.append(pred_lab.cpu().numpy())
            target_lab_batches.append(batch["target"].cpu().numpy())
            if lab_target_mode == "residual-mean":
                baseline_lab_batches.append(batch["baseline_lab"].cpu().numpy())
                target_lab_raw_batches.append(batch["target_lab"].cpu().numpy())

        if uses_spectrum_target:
            if spectrum_scaler is None:
                raise RuntimeError("spectrum_scaler is required for spectrum evaluation")
            pred_spectrum = pred if output_mode == "spectrum" else pred[:, 3:]
            target_spectrum = batch["target_spectrum"]
            spectrum_loss = criterion(pred_spectrum, target_spectrum)
            total_spectrum_loss += float(spectrum_loss.item())
            spectrum_count += target_spectrum.numel()
            if spectrum_smoothness_loss_weight > 0:
                smoothness_loss = spectrum_smoothness_loss(pred_spectrum)
                total_smoothness_loss += float(smoothness_loss.item()) * pred_spectrum.shape[0]
                smoothness_count += pred_spectrum.shape[0]
            if lab_from_spectrum_loss_weight > 0:
                if spectrum_to_lab is None:
                    raise RuntimeError("spectrum_to_lab is required for lab-from-spectrum evaluation")
                pred_lab_from_spectrum = spectrum_to_lab(pred_spectrum)
                lab_from_spectrum_loss = criterion(pred_lab_from_spectrum, batch["target"])
                total_lab_from_spectrum_loss += float(lab_from_spectrum_loss.item())
                lab_from_spectrum_count += batch["target"].numel()
            pred_spectrum_batches.append(pred_spectrum.cpu().numpy())
            target_spectrum_batches.append(target_spectrum.cpu().numpy())

    metrics: dict[str, float] = {}

    if output_mode in {"lab", "lab-spectrum"}:
        pred_norm = np.concatenate(pred_lab_batches, axis=0)
        target_norm = np.concatenate(target_lab_batches, axis=0)
        pred_target = target_scaler.inverse_transform(pred_norm)
        target_decoded = target_scaler.inverse_transform(target_norm)
        if lab_target_mode == "residual-mean":
            baseline_lab = np.concatenate(baseline_lab_batches, axis=0)
            pred_lab = baseline_lab + pred_target
            target_lab = np.concatenate(target_lab_raw_batches, axis=0)
        else:
            pred_lab = pred_target
            target_lab = target_decoded
        abs_err = np.abs(pred_lab - target_lab)
        de = delta_e76(pred_lab, target_lab)
        metrics.update(
            {
                "mse_normalized": total_lab_loss / max(lab_count, 1),
                "mae_L": float(abs_err[:, 0].mean()),
                "mae_a": float(abs_err[:, 1].mean()),
                "mae_b": float(abs_err[:, 2].mean()),
                "mae_Lab": float(abs_err.mean()),
                "delta_e76_mean": float(de.mean()),
                "delta_e76_median": float(np.median(de)),
                "delta_e76_p95": float(np.percentile(de, 95)),
            }
        )

    if uses_spectrum_target:
        pred_spectrum_norm = np.concatenate(pred_spectrum_batches, axis=0)
        target_spectrum_norm = np.concatenate(target_spectrum_batches, axis=0)
        pred_spectrum = spectrum_scaler.inverse_transform(pred_spectrum_norm)
        target_spectrum = spectrum_scaler.inverse_transform(target_spectrum_norm)
        spectrum_err = pred_spectrum - target_spectrum
        spectrum_mse = total_spectrum_loss / max(spectrum_count, 1)
        smoothness_mse = (
            total_smoothness_loss / max(smoothness_count, 1)
            if spectrum_smoothness_loss_weight > 0
            else 0.0
        )
        lab_from_spectrum_mse = (
            total_lab_from_spectrum_loss / max(lab_from_spectrum_count, 1)
            if lab_from_spectrum_loss_weight > 0
            else 0.0
        )
        metrics.update(
            {
                "mse_spectrum_normalized": spectrum_mse,
                "mae_spectrum": float(np.abs(spectrum_err).mean()),
                "rmse_spectrum": float(np.sqrt(np.mean(np.square(spectrum_err)))),
            }
        )
        if spectrum_smoothness_loss_weight > 0:
            metrics["mse_spectrum_smoothness"] = smoothness_mse
        if lab_from_spectrum_loss_weight > 0:
            metrics["mse_lab_from_spectrum_normalized"] = lab_from_spectrum_mse
        if output_mode == "lab-spectrum":
            metrics["loss_normalized"] = (
                metrics["mse_normalized"]
                + spectrum_loss_weight * spectrum_mse
                + spectrum_smoothness_loss_weight * smoothness_mse
                + lab_from_spectrum_loss_weight * lab_from_spectrum_mse
            )

        if output_mode == "spectrum":
            if not target_spectrum_wavelengths:
                raise RuntimeError("target_spectrum_wavelengths is required for spectrum-to-Lab evaluation")
            pred_lab = spectra_to_lab(
                target_spectrum_wavelengths,
                pred_spectrum,
                illuminant=spectrum_lab_illuminant,
                observer=spectrum_lab_observer,
            )
            target_lab = spectra_to_lab(
                target_spectrum_wavelengths,
                target_spectrum,
                illuminant=spectrum_lab_illuminant,
                observer=spectrum_lab_observer,
            )
            abs_err = np.abs(pred_lab - target_lab)
            de = delta_e76(pred_lab, target_lab)
            metrics.update(
                {
                    "mse_normalized": spectrum_mse,
                    "mae_L": float(abs_err[:, 0].mean()),
                    "mae_a": float(abs_err[:, 1].mean()),
                    "mae_b": float(abs_err[:, 2].mean()),
                    "mae_Lab": float(abs_err.mean()),
                    "delta_e76_mean": float(de.mean()),
                    "delta_e76_median": float(np.median(de)),
                    "delta_e76_p95": float(np.percentile(de, 95)),
                    "loss_normalized": (
                        spectrum_mse
                        + spectrum_smoothness_loss_weight * smoothness_mse
                        + lab_from_spectrum_loss_weight * lab_from_spectrum_mse
                    ),
                }
            )
    return metrics


def spectrum_smoothness_loss(spectrum: torch.Tensor) -> torch.Tensor:
    if spectrum.shape[-1] < 3:
        return spectrum.new_tensor(0.0)
    second_diff = spectrum[:, 2:] - 2 * spectrum[:, 1:-1] + spectrum[:, :-2]
    return torch.mean(torch.square(second_diff))


def lab_delta_e76_loss(
    pred_lab_norm: torch.Tensor,
    batch: dict[str, torch.Tensor],
    target_scaler: StandardScaler,
    lab_target_mode: str,
) -> torch.Tensor:
    lab_mean = torch.as_tensor(target_scaler.mean, dtype=pred_lab_norm.dtype, device=pred_lab_norm.device)
    lab_std = torch.as_tensor(target_scaler.std, dtype=pred_lab_norm.dtype, device=pred_lab_norm.device)
    pred_target_lab = pred_lab_norm * lab_std + lab_mean
    if lab_target_mode == "residual-mean":
        pred_lab = batch["baseline_lab"] + pred_target_lab
    else:
        pred_lab = pred_target_lab
    return torch.linalg.vector_norm(pred_lab - batch["target_lab"], dim=-1).mean()


def compute_loss(
    pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
    criterion: nn.Module,
    spectrum_loss_weight: float,
    output_mode: str,
    spectrum_smoothness_loss_weight: float = 0.0,
    lab_from_spectrum_loss_weight: float = 0.0,
    spectrum_to_lab: DifferentiableSpectrumToLab | None = None,
    delta_e_loss_weight: float = 0.0,
    target_scaler: StandardScaler | None = None,
    lab_target_mode: str = "direct",
) -> tuple[torch.Tensor, dict[str, float]]:
    if output_mode == "lab":
        lab_loss = criterion(pred, batch["target"])
        loss = lab_loss
        parts = {"lab_loss": float(lab_loss.detach().cpu())}
        if delta_e_loss_weight > 0:
            if target_scaler is None:
                raise RuntimeError("target_scaler is required when delta_e_loss_weight > 0")
            delta_e_loss = lab_delta_e76_loss(pred, batch, target_scaler, lab_target_mode)
            loss = loss + delta_e_loss_weight * delta_e_loss
            parts["delta_e76_loss"] = float(delta_e_loss.detach().cpu())
        return loss, parts

    pred_spectrum = pred if output_mode == "spectrum" else pred[:, 3:]
    spectrum_loss = criterion(pred_spectrum, batch["target_spectrum"])
    smoothness_loss = (
        spectrum_smoothness_loss(pred_spectrum)
        if spectrum_smoothness_loss_weight > 0
        else None
    )
    lab_from_spectrum_loss = None
    if lab_from_spectrum_loss_weight > 0:
        if spectrum_to_lab is None:
            raise RuntimeError("spectrum_to_lab is required when lab_from_spectrum_loss_weight > 0")
        pred_lab_from_spectrum = spectrum_to_lab(pred_spectrum)
        lab_from_spectrum_loss = criterion(pred_lab_from_spectrum, batch["target"])

    if output_mode == "spectrum":
        loss = spectrum_loss
        parts = {"spectrum_loss": float(spectrum_loss.detach().cpu())}
    else:
        lab_loss = criterion(pred[:, :3], batch["target"])
        loss = lab_loss + spectrum_loss_weight * spectrum_loss
        parts = {
            "lab_loss": float(lab_loss.detach().cpu()),
            "spectrum_loss": float(spectrum_loss.detach().cpu()),
        }
        if delta_e_loss_weight > 0:
            if target_scaler is None:
                raise RuntimeError("target_scaler is required when delta_e_loss_weight > 0")
            delta_e_loss = lab_delta_e76_loss(pred[:, :3], batch, target_scaler, lab_target_mode)
            loss = loss + delta_e_loss_weight * delta_e_loss
            parts["delta_e76_loss"] = float(delta_e_loss.detach().cpu())

    if smoothness_loss is not None:
        loss = loss + spectrum_smoothness_loss_weight * smoothness_loss
        parts["spectrum_smoothness_loss"] = float(smoothness_loss.detach().cpu())
    if lab_from_spectrum_loss is not None:
        loss = loss + lab_from_spectrum_loss_weight * lab_from_spectrum_loss
        parts["lab_from_spectrum_loss"] = float(lab_from_spectrum_loss.detach().cpu())
    return loss, parts


def fit_target_spectrum_scaler(records: list[Any]) -> StandardScaler:
    missing = [rec.label for rec in records if rec.target_spectrum is None]
    if missing:
        examples = ", ".join(missing[:8])
        raise ValueError(f"Missing target spectrum for {len(missing)} records: {examples}")
    return StandardScaler.fit(np.stack([rec.target_spectrum for rec in records], axis=0))


def target_spectrum_dim(records: list[Any]) -> int:
    for rec in records:
        if rec.target_spectrum is not None:
            return int(rec.target_spectrum.shape[0])
    return 0


def lab_training_targets(records: list[Any], encoder: Any, lab_target_mode: str) -> np.ndarray:
    if lab_target_mode == "direct":
        return np.stack([rec.target_lab for rec in records], axis=0)
    if lab_target_mode != "residual-mean":
        raise ValueError(f"Unsupported lab_target_mode: {lab_target_mode!r}")
    targets = []
    for rec in records:
        lab_a = np.asarray(encoder.lab_by_code[rec.color_a], dtype=np.float32)
        lab_b = np.asarray(encoder.lab_by_code[rec.color_b], dtype=np.float32)
        targets.append(rec.target_lab - (lab_a + lab_b) * 0.5)
    return np.stack(targets, axis=0)


def target_spectrum_wavelengths_from_args(args: argparse.Namespace) -> list[float]:
    return [
        float(w)
        for w in np.arange(
            args.target_spectrum_min,
            args.target_spectrum_max + 0.5 * args.target_spectrum_step,
            args.target_spectrum_step,
        )
    ]


def _existing_rule_paths(args: argparse.Namespace) -> list[str]:
    paths = [args.rules_csv]
    for path in args.extra_rules_csv or []:
        if path and Path(path).exists():
            paths.append(path)
    return paths


def _load_record_splits(args: argparse.Namespace) -> tuple[list[Any], list[Any], list[Any], list[str]]:
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.lab_csv:
        lab_tables = [args.lab_csv] + [path for path in (args.extra_lab_csv or []) if path]
        records: list[Any] = []
        for lab_csv in lab_tables:
            table_records, _, _, _, _ = load_mix_records(
                lab_csv,
                spectrum_min=args.spectrum_min,
                spectrum_max=args.spectrum_max,
                spectrum_step=args.spectrum_step,
                use_spectrum=not args.no_spectrum,
                include_target_spectrum=args.predict_spectrum,
                target_spectrum_min=args.target_spectrum_min,
                target_spectrum_max=args.target_spectrum_max,
                target_spectrum_step=args.target_spectrum_step,
            )
            records.extend(table_records)
        train_records, val_records, test_records = split_by_pair(
            records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=split_seed
        )
        return train_records, val_records, test_records, lab_tables

    train_records, _, _, _, _ = load_mix_records(
        args.train_csv,
        spectrum_min=args.spectrum_min,
        spectrum_max=args.spectrum_max,
        spectrum_step=args.spectrum_step,
        use_spectrum=not args.no_spectrum,
        include_target_spectrum=args.predict_spectrum,
        target_spectrum_min=args.target_spectrum_min,
        target_spectrum_max=args.target_spectrum_max,
        target_spectrum_step=args.target_spectrum_step,
    )
    if not args.val_csv:
        train_records, val_records, test_records = split_by_pair(
            train_records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=split_seed
        )
        return train_records, val_records, test_records, [args.train_csv]

    val_records, _, _, _, _ = load_mix_records(
        args.val_csv,
        spectrum_min=args.spectrum_min,
        spectrum_max=args.spectrum_max,
        spectrum_step=args.spectrum_step,
        use_spectrum=not args.no_spectrum,
        include_target_spectrum=args.predict_spectrum,
        target_spectrum_min=args.target_spectrum_min,
        target_spectrum_max=args.target_spectrum_max,
        target_spectrum_step=args.target_spectrum_step,
    )
    test_records = []
    lab_tables = [args.train_csv, args.val_csv]
    if args.test_csv:
        test_records, _, _, _, _ = load_mix_records(
            args.test_csv,
            spectrum_min=args.spectrum_min,
            spectrum_max=args.spectrum_max,
            spectrum_step=args.spectrum_step,
            use_spectrum=not args.no_spectrum,
            include_target_spectrum=args.predict_spectrum,
            target_spectrum_min=args.target_spectrum_min,
            target_spectrum_max=args.target_spectrum_max,
            target_spectrum_step=args.target_spectrum_step,
        )
        lab_tables.append(args.test_csv)
    return train_records, val_records, test_records, lab_tables


def train(args: argparse.Namespace) -> dict[str, Any]:
    requested_output_mode = args.output_mode
    args.output_mode = resolve_output_mode(args)
    if args.model == "spectrum-concat-mlp":
        if requested_output_mode and requested_output_mode != "spectrum":
            raise ValueError("--model spectrum-concat-mlp only supports --output-mode spectrum")
        args.output_mode = "spectrum"
    args.predict_spectrum = mode_uses_target_spectrum(args.output_mode)
    if args.model == "delta-symmetric":
        if args.output_mode != "lab":
            raise ValueError("--model delta-symmetric currently supports --output-mode lab only")
        args.lab_target_mode = "residual-mean"
    if args.lab_target_mode == "residual-mean" and args.output_mode != "lab":
        raise ValueError("--lab-target-mode residual-mean currently supports --output-mode lab only")
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records, val_records, test_records, lab_tables = _load_record_splits(args)
    if not train_records or not val_records:
        raise ValueError("Train/val split produced an empty split. Provide --val-csv or adjust split ratios.")

    encoder = build_feature_encoder(
        lab_tables,
        _existing_rule_paths(args),
        train_records=train_records,
        use_legacy_pigment_id=args.use_legacy_pigment_id,
        spectrum_min=args.spectrum_min,
        spectrum_max=args.spectrum_max,
        spectrum_step=args.spectrum_step,
        use_spectrum=not args.no_spectrum,
        use_lab_features=mode_uses_lab_features(args.output_mode),
        drop_input_features=args.drop_input_feature,
        spectrum_feature_mode=args.spectrum_feature_mode,
    )
    target_scaler = StandardScaler.fit(lab_training_targets(train_records, encoder, args.lab_target_mode))
    target_spectrum_scaler = fit_target_spectrum_scaler(train_records) if mode_uses_target_spectrum(args.output_mode) else None
    spectrum_target_dim = target_spectrum_dim(train_records) if mode_uses_target_spectrum(args.output_mode) else 0
    output_dim = spectrum_target_dim if args.output_mode == "spectrum" else 3 + spectrum_target_dim
    target_spectrum_wavelengths = target_spectrum_wavelengths_from_args(args) if mode_uses_target_spectrum(args.output_mode) else []

    train_loader = make_loader(
        train_records,
        encoder,
        target_scaler,
        batch_size=args.batch_size,
        shuffle=True,
        target_spectrum_scaler=target_spectrum_scaler,
        augment_swap=args.augment_swap,
        num_workers=args.num_workers,
        lab_target_mode=args.lab_target_mode,
    )
    val_loader = make_loader(
        val_records,
        encoder,
        target_scaler,
        batch_size=args.batch_size,
        shuffle=False,
        target_spectrum_scaler=target_spectrum_scaler,
        lab_target_mode=args.lab_target_mode,
    )
    test_loader = None
    if test_records:
        test_loader = make_loader(
            test_records,
            encoder,
            target_scaler,
            batch_size=args.batch_size,
            shuffle=False,
            target_spectrum_scaler=target_spectrum_scaler,
        )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    spectrum_to_lab = None
    if args.lab_from_spectrum_loss_weight > 0:
        if not mode_uses_target_spectrum(args.output_mode) or target_spectrum_scaler is None:
            raise ValueError("--lab-from-spectrum-loss-weight requires spectrum targets")
        spectrum_to_lab = DifferentiableSpectrumToLab(
            target_spectrum_wavelengths,
            spectrum_scaler=target_spectrum_scaler,
            target_scaler=target_scaler,
        ).to(device)
    spectrum_input_dim = encoder.spectrum_feature_dim if encoder.use_spectrum else 0
    pigment_encoder_type = args.pigment_encoder if spectrum_input_dim > 0 else "flat"
    metadata_dim = encoder.numeric_dim - spectrum_input_dim if pigment_encoder_type == "conv" else None
    if args.model == "concat-mlp":
        model = ConcatMixMLP(
            numeric_dim=encoder.numeric_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=args.dropout,
            output_dim=output_dim,
        ).to(device)
    elif args.model == "spectrum-concat-mlp":
        if spectrum_input_dim <= 0:
            raise ValueError("--model spectrum-concat-mlp requires source spectrum input; do not use --no-spectrum")
        model = SpectrumConcatMLP(
            spectrum_dim=spectrum_input_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=args.dropout,
            output_dim=output_dim,
        ).to(device)
    elif args.model == "residual-symmetric":
        model = ResidualSymmetricMixNet(
            numeric_dim=encoder.numeric_dim,
            pigment_hidden_dim=args.pigment_hidden_dim,
            pigment_output_dim=args.pigment_output_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=args.dropout,
            output_dim=output_dim,
            head_type="spectrum" if args.output_mode == "spectrum" else "split",
            residual_blocks=args.residual_blocks,
        ).to(device)
    elif args.model == "delta-symmetric":
        model = DeltaSymmetricMixNet(
            numeric_dim=encoder.numeric_dim,
            pigment_hidden_dim=args.pigment_hidden_dim,
            pigment_output_dim=args.pigment_output_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=args.dropout,
            output_dim=output_dim,
            encoder_type=pigment_encoder_type,
            metadata_dim=metadata_dim,
            spectrum_dim=spectrum_input_dim if pigment_encoder_type == "conv" else 0,
        ).to(device)
    else:
        model = SymmetricMixNet(
            numeric_dim=encoder.numeric_dim,
            pigment_hidden_dim=args.pigment_hidden_dim,
            pigment_output_dim=args.pigment_output_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=args.dropout,
            output_dim=output_dim,
            head_type="spectrum" if args.output_mode == "spectrum" else "split",
            pigment_encoder_type=pigment_encoder_type,
            metadata_dim=metadata_dim,
            spectrum_dim=spectrum_input_dim if pigment_encoder_type == "conv" else 0,
        ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    if args.loss_fn == "mse":
        criterion = nn.MSELoss()
    else:
        criterion = nn.SmoothL1Loss(beta=args.huber_beta)

    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    split_sizes = {"train": len(train_records), "val": len(val_records)}
    if test_records:
        split_sizes["test"] = len(test_records)

    history: list[dict[str, Any]] = []
    progress = tqdm(range(1, args.epochs + 1), desc="training", ncols=100)
    for epoch in progress:
        model.train()
        train_loss = 0.0
        train_count = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss, loss_parts = compute_loss(
                pred,
                batch,
                criterion,
                spectrum_loss_weight=args.spectrum_loss_weight,
                output_mode=args.output_mode,
                spectrum_smoothness_loss_weight=args.spectrum_smoothness_loss_weight,
                lab_from_spectrum_loss_weight=args.lab_from_spectrum_loss_weight,
                spectrum_to_lab=spectrum_to_lab,
                delta_e_loss_weight=args.delta_e_loss_weight,
                target_scaler=target_scaler,
                lab_target_mode=args.lab_target_mode,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += float(loss.item()) * batch["target"].shape[0]
            train_count += batch["target"].shape[0]

        val_metrics = evaluate(
            model,
            val_loader,
            target_scaler,
            device,
            spectrum_scaler=target_spectrum_scaler,
            spectrum_loss_weight=args.spectrum_loss_weight,
            spectrum_smoothness_loss_weight=args.spectrum_smoothness_loss_weight,
            lab_from_spectrum_loss_weight=args.lab_from_spectrum_loss_weight,
            spectrum_to_lab=spectrum_to_lab,
            output_mode=args.output_mode,
            lab_target_mode=args.lab_target_mode,
            target_spectrum_wavelengths=target_spectrum_wavelengths,
        )
        val_score = val_metrics["delta_e76_mean"]
        scheduler.step(val_score)

        row = {
            "epoch": epoch,
            "train_mse_normalized": train_loss / max(train_count, 1),
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        progress.set_postfix(train=f"{row['train_mse_normalized']:.4f}", val_de=f"{val_score:.3f}")

        if val_score < best_val - args.min_delta:
            best_val = val_score
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                encoder=encoder,
                target_scaler=target_scaler,
                target_spectrum_scaler=target_spectrum_scaler,
                args=args,
                split_sizes=split_sizes,
                best_epoch=best_epoch,
                best_val_delta_e76=best_val,
            )
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            break

    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val_metrics = evaluate(
        model,
        val_loader,
        target_scaler,
        device,
        spectrum_scaler=target_spectrum_scaler,
        spectrum_loss_weight=args.spectrum_loss_weight,
        lab_from_spectrum_loss_weight=args.lab_from_spectrum_loss_weight,
        spectrum_to_lab=spectrum_to_lab,
        output_mode=args.output_mode,
        lab_target_mode=args.lab_target_mode,
        target_spectrum_wavelengths=target_spectrum_wavelengths,
    )
    test_metrics = (
        evaluate(
            model,
            test_loader,
            target_scaler,
            device,
            spectrum_scaler=target_spectrum_scaler,
            spectrum_loss_weight=args.spectrum_loss_weight,
            spectrum_smoothness_loss_weight=args.spectrum_smoothness_loss_weight,
            lab_from_spectrum_loss_weight=args.lab_from_spectrum_loss_weight,
            spectrum_to_lab=spectrum_to_lab,
            output_mode=args.output_mode,
            lab_target_mode=args.lab_target_mode,
            target_spectrum_wavelengths=target_spectrum_wavelengths,
        )
        if test_loader is not None
        else None
    )

    metrics = {
        "best_epoch": best_epoch,
        "split_sizes": split_sizes,
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    encoder: Any,
    target_scaler: StandardScaler,
    target_spectrum_scaler: StandardScaler | None,
    args: argparse.Namespace,
    split_sizes: dict[str, int],
    best_epoch: int,
    best_val_delta_e76: float,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "encoder": encoder.to_dict(),
        "target_scaler": target_scaler.to_dict(),
        "model_config": {
            "model": args.model,
            "lab_target_mode": args.lab_target_mode,
            "numeric_dim": encoder.numeric_dim,
            "pigment_hidden_dim": args.pigment_hidden_dim,
            "pigment_output_dim": args.pigment_output_dim,
            "pair_hidden_dim": args.pair_hidden_dim,
            "dropout": args.dropout,
            "residual_blocks": args.residual_blocks,
            "loss_fn": args.loss_fn,
            "huber_beta": args.huber_beta,
            "delta_e_loss_weight": args.delta_e_loss_weight,
            "drop_input_features": args.drop_input_feature,
            "spectrum_feature_mode": args.spectrum_feature_mode,
            "output_dim": (
                len(target_spectrum_scaler.mean)
                if args.output_mode == "spectrum" and target_spectrum_scaler is not None
                else 3 + (len(target_spectrum_scaler.mean) if target_spectrum_scaler is not None else 0)
            ),
            "head_type": "spectrum" if args.output_mode == "spectrum" else "split",
            "pigment_encoder_type": args.pigment_encoder if encoder.use_spectrum else "flat",
            "metadata_dim": encoder.numeric_dim - encoder.spectrum_feature_dim if encoder.use_spectrum and args.pigment_encoder == "conv" else None,
            "spectrum_dim": (
                encoder.spectrum_feature_dim
                if args.model == "spectrum-concat-mlp"
                else encoder.spectrum_feature_dim
                if encoder.use_spectrum and args.pigment_encoder == "conv"
                else 0
            ),
        },
        "target_spectrum_scaler": target_spectrum_scaler.to_dict() if target_spectrum_scaler is not None else None,
        "target_spectrum_wavelengths": (
            target_spectrum_wavelengths_from_args(args) if mode_uses_target_spectrum(args.output_mode) else []
        ),
        "training_args": vars(args),
        "split_sizes": split_sizes,
        "best_epoch": best_epoch,
        "best_val_delta_e76": best_val_delta_e76,
    }
    torch.save(payload, path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a symmetric 1:1 pigment mixing model.")
    parser.add_argument("--train-csv", default="data/Lab训练总表.csv")
    parser.add_argument("--val-csv", default="data/Lab验证总表.csv")
    parser.add_argument("--test-csv", default="")
    parser.add_argument("--lab-csv", default="", help="Legacy mode: split one or more Lab tables into train/val/test by pigment pair.")
    parser.add_argument("--extra-lab-csv", nargs="*", default=[], help="Additional Lab tables to merge with --lab-csv before internal splitting.")
    parser.add_argument("--rules-csv", default="data/编号规则.csv")
    parser.add_argument("--extra-rules-csv", nargs="*", default=["data/测试组编号.csv"])
    parser.add_argument("--output-dir", default="outputs/default")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Seed used only for train/val/test splitting. Defaults to --seed for backward compatibility.",
    )
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model", choices=["symmetric", "residual-symmetric", "delta-symmetric", "concat-mlp", "spectrum-concat-mlp"], default="symmetric", help="Model architecture: current symmetric encoder model, plain concatenated MLP baseline, or source-spectrum-only MLP.")
    parser.add_argument("--pigment-hidden-dim", type=int, default=64)
    parser.add_argument("--pigment-output-dim", type=int, default=64)
    parser.add_argument("--pair-hidden-dim", type=int, default=128)
    parser.add_argument("--residual-blocks", type=int, default=2, help="Number of residual MLP blocks for --model residual-symmetric.")
    parser.add_argument("--pigment-encoder", choices=["conv", "flat"], default="conv", help="How to encode per-pigment features; conv uses a separate 1D spectrum encoder.")
    parser.add_argument("--spectrum-min", type=float, default=340.0, help="Minimum reflectance wavelength to use, inclusive.")
    parser.add_argument("--spectrum-max", type=float, default=780.0, help="Maximum reflectance wavelength to use, inclusive.")
    parser.add_argument("--spectrum-step", type=float, default=1.0, help="Reflectance wavelength sampling interval in nm.")
    parser.add_argument("--no-spectrum", action="store_true", help="Do not include reflectance spectrum features.")
    parser.add_argument(
        "--spectrum-feature-mode",
        choices=["reflectance", "km", "reflectance-km"],
        default="reflectance",
        help="Input spectrum representation: corrected reflectance, Kubelka-Munk K/S, or both concatenated.",
    )
    parser.add_argument(
        "--drop-input-feature",
        choices=["mesh", "dilution", "pigment_property"],
        action="append",
        default=[],
        help="Drop one continuous pigment input feature. Can be repeated for ablations.",
    )
    parser.add_argument(
        "--lab-target-mode",
        choices=["direct", "residual-mean"],
        default="direct",
        help="Lab supervision target: direct Lab, or residual from mean single-pigment Lab.",
    )
    parser.add_argument(
        "--output-mode",
        choices=["lab", "lab-spectrum", "spectrum"],
        default="",
        help="Prediction target layout. Empty keeps legacy behavior: lab, or lab-spectrum when --predict-spectrum is set.",
    )
    parser.add_argument("--predict-spectrum", action="store_true", help="Legacy alias for --output-mode lab-spectrum.")
    parser.add_argument("--target-spectrum-min", type=float, default=340.0, help="Minimum target-spectrum wavelength, inclusive.")
    parser.add_argument("--target-spectrum-max", type=float, default=780.0, help="Maximum target-spectrum wavelength, inclusive.")
    parser.add_argument("--target-spectrum-step", type=float, default=10.0, help="Target-spectrum output sampling interval in nm.")
    parser.add_argument("--spectrum-loss-weight", type=float, default=0.1, help="Weight for auxiliary spectrum MSE loss.")
    parser.add_argument(
        "--spectrum-smoothness-loss-weight",
        type=float,
        default=0.0,
        help="Weight for second-difference smoothness penalty on predicted normalized spectrum.",
    )
    parser.add_argument(
        "--lab-from-spectrum-loss-weight",
        type=float,
        default=0.0,
        help="Weight for differentiable Lab loss computed from the predicted target spectrum.",
    )
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loss-fn", choices=["mse", "huber"], default="mse", help="Training loss for normalized targets; evaluation metrics are unchanged.")
    parser.add_argument("--huber-beta", type=float, default=1.0, help="Beta parameter for --loss-fn huber / SmoothL1Loss.")
    parser.add_argument(
        "--delta-e-loss-weight",
        type=float,
        default=0.0,
        help="Optional weight for raw Lab Delta E76 loss added to the normalized training loss.",
    )
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--augment-swap", action="store_true", help="Duplicate train rows as B+A. Not required for symmetry.")
    parser.add_argument(
        "--use-legacy-pigment-id",
        action="store_true",
        help="Use continuous C-number pigment_id instead of one-hot pigment_C* features for ablation only.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    metrics = train(args)
    print(json.dumps({"best_epoch": metrics["best_epoch"], "val": metrics["val"], "test": metrics["test"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
