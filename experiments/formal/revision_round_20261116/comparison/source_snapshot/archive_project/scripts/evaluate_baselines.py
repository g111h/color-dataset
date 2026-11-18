from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from color_mix.data import MixRecord, build_feature_encoder, load_mix_records, split_by_pair
from color_mix.features import PigmentFeatureEncoder, StandardScaler


DEFAULTS: dict[str, Any] = {
    "train_csv": "data/Lab训练总表.csv",
    "val_csv": "data/Lab验证总表.csv",
    "test_csv": "",
    "lab_csv": "",
    "extra_lab_csv": [],
    "rules_csv": "data/编号规则.csv",
    "extra_rules_csv": ["data/测试组编号.csv"],
    "spectrum_min": 340.0,
    "spectrum_max": 780.0,
    "spectrum_step": 1.0,
    "spectrum_feature_mode": "reflectance",
    "no_spectrum": False,
    "drop_input_feature": [],
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "seed": 42,
    "split_seed": None,
}


TRAIN_DEFAULTS: dict[str, Any] = {
    "epochs": 300,
    "batch_size": 64,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "dropout": 0.05,
    "hidden_dim": 128,
    "embedding_dim": 64,
    "patience": 80,
    "min_delta": 1e-4,
    "grad_clip": 5.0,
    "loss_fn": "mse",
    "huber_beta": 1.0,
    "lr_scheduler_patience": 20,
}


class PairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        records: list[MixRecord],
        target_scaler: StandardScaler,
        input_builder: "PairInputBuilder",
    ) -> None:
        self.records = records
        self.target_scaler = target_scaler
        self.input_builder = input_builder

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        x = self.input_builder.build_pair(rec.color_a, rec.color_b)
        y = self.target_scaler.transform(rec.target_lab)
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(rec.target_lab, dtype=torch.float32),
        )


class PairInputBuilder:
    def build_pair(self, color_a: str, color_b: str) -> np.ndarray:
        raise NotImplementedError


class OpticalInputBuilder(PairInputBuilder):
    def __init__(self, encoder: PigmentFeatureEncoder, scaler: StandardScaler) -> None:
        if not encoder.spectrum_by_code:
            raise ValueError("Optical-only baseline requires source reflectance spectra.")
        self.encoder = encoder
        self.scaler = scaler

    @property
    def feature_dim(self) -> int:
        return 3 + len(self.encoder.spectrum_wavelengths)

    def raw_one(self, code: str) -> np.ndarray:
        lab = np.asarray(self.encoder.lab_by_code[code], dtype=np.float32)
        spectrum = np.asarray(self.encoder.spectrum_by_code[code], dtype=np.float32)
        return np.concatenate([lab, spectrum], axis=0)

    def build_pair(self, color_a: str, color_b: str) -> np.ndarray:
        feat_a = self.scaler.transform(self.raw_one(color_a))
        feat_b = self.scaler.transform(self.raw_one(color_b))
        return np.stack([feat_a, feat_b], axis=0).astype(np.float32)


class FullConcatInputBuilder(PairInputBuilder):
    def __init__(self, encoder: PigmentFeatureEncoder) -> None:
        self.encoder = encoder

    @property
    def feature_dim(self) -> int:
        return self.encoder.numeric_dim

    def build_pair(self, color_a: str, color_b: str) -> np.ndarray:
        feat_a = self.encoder.encode_one(color_a)["numeric"]
        feat_b = self.encoder.encode_one(color_b)["numeric"]
        return np.concatenate([feat_a, feat_b], axis=0).astype(np.float32)


def make_mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, max(hidden_dim // 2, output_dim)),
        nn.SiLU(),
        nn.Linear(max(hidden_dim // 2, output_dim), output_dim),
    )


class OpticalOnlySymmetricMLP(nn.Module):
    """Symmetric baseline using only per-pigment Lab and source reflectance spectra."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.SiLU(),
        )
        self.head = make_mlp(embedding_dim * 3, hidden_dim, 3, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.encoder(x[:, 0])
        h2 = self.encoder(x[:, 1])
        pair = torch.cat([(h1 + h2) * 0.5, torch.abs(h1 - h2), h1 * h2], dim=-1)
        return self.head(pair)


class NonSymmetricConcatMLP(nn.Module):
    """Plain A/B concatenation baseline; output can change when A and B are swapped."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = make_mlp(feature_dim * 2, hidden_dim, 3, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def delta_e76(pred_lab: np.ndarray, true_lab: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred_lab - true_lab, axis=-1)


def aggregate_metrics(pred_lab: np.ndarray, true_lab: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(pred_lab - true_lab)
    de = delta_e76(pred_lab, true_lab)
    return {
        "count": int(true_lab.shape[0]),
        "mae_L": float(abs_err[:, 0].mean()),
        "mae_a": float(abs_err[:, 1].mean()),
        "mae_b": float(abs_err[:, 2].mean()),
        "mae_Lab": float(abs_err.mean()),
        "delta_e76_mean": float(de.mean()),
        "delta_e76_median": float(np.median(de)),
        "delta_e76_p95": float(np.percentile(de, 95)),
        "delta_e76_lt5_ratio": float(np.mean(de < 5.0)),
    }


def load_checkpoint_args(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return dict(ckpt.get("training_args", {}))


def load_checkpoint_payload(path: str) -> dict[str, Any]:
    if not path:
        return {}
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return {}
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    ckpt_args = load_checkpoint_args(Path(args.checkpoint)) if args.checkpoint else {}
    cfg = dict(DEFAULTS)
    cfg.update({key: value for key, value in ckpt_args.items() if key in DEFAULTS and value is not None})

    for key in DEFAULTS:
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    return cfg


def resolve_training_options(args: argparse.Namespace, checkpoint_payload: dict[str, Any]) -> dict[str, Any]:
    ckpt_args = dict(checkpoint_payload.get("training_args", {}))
    options = dict(TRAIN_DEFAULTS)
    for key in options:
        if key in ckpt_args and ckpt_args[key] is not None:
            options[key] = ckpt_args[key]
    model_config = dict(checkpoint_payload.get("model_config", {}))
    if "dropout" in model_config and model_config["dropout"] is not None:
        options["dropout"] = model_config["dropout"]
    for key in options:
        value = getattr(args, key, None)
        if value is not None:
            options[key] = value
    options["epochs"] = int(options["epochs"])
    options["batch_size"] = int(options["batch_size"])
    options["patience"] = int(options["patience"])
    options["lr_scheduler_patience"] = int(options["lr_scheduler_patience"])
    options["hidden_dim"] = int(options["hidden_dim"])
    options["embedding_dim"] = int(options["embedding_dim"])
    options["lr"] = float(options["lr"])
    options["weight_decay"] = float(options["weight_decay"])
    options["dropout"] = float(options["dropout"])
    options["min_delta"] = float(options["min_delta"])
    options["grad_clip"] = float(options["grad_clip"])
    options["huber_beta"] = float(options["huber_beta"])
    return options


def load_record_splits(cfg: dict[str, Any]) -> tuple[list[MixRecord], list[MixRecord], list[MixRecord], list[str]]:
    split_seed = cfg["seed"] if cfg.get("split_seed") is None else cfg["split_seed"]
    common_kwargs = {
        "spectrum_min": cfg["spectrum_min"],
        "spectrum_max": cfg["spectrum_max"],
        "spectrum_step": cfg["spectrum_step"],
        "use_spectrum": not bool(cfg["no_spectrum"]),
    }

    if cfg.get("lab_csv"):
        lab_tables = [cfg["lab_csv"]] + [path for path in cfg.get("extra_lab_csv", []) if path]
        records: list[MixRecord] = []
        for lab_csv in lab_tables:
            table_records, *_ = load_mix_records(lab_csv, **common_kwargs)
            records.extend(table_records)
        train_records, val_records, test_records = split_by_pair(
            records,
            val_ratio=float(cfg["val_ratio"]),
            test_ratio=float(cfg["test_ratio"]),
            seed=int(split_seed),
        )
        return train_records, val_records, test_records, lab_tables

    train_records, *_ = load_mix_records(cfg["train_csv"], **common_kwargs)
    lab_tables = [cfg["train_csv"]]
    if cfg.get("val_csv"):
        val_records, *_ = load_mix_records(cfg["val_csv"], **common_kwargs)
        lab_tables.append(cfg["val_csv"])
        test_records: list[MixRecord] = []
    else:
        train_records, val_records, test_records = split_by_pair(
            train_records,
            val_ratio=float(cfg["val_ratio"]),
            test_ratio=float(cfg["test_ratio"]),
            seed=int(split_seed),
        )
    if cfg.get("test_csv"):
        test_records, *_ = load_mix_records(cfg["test_csv"], **common_kwargs)
        lab_tables.append(cfg["test_csv"])
    return train_records, val_records, test_records, lab_tables


def existing_rule_paths(cfg: dict[str, Any]) -> list[str]:
    paths = [cfg["rules_csv"]]
    for path in cfg.get("extra_rules_csv", []) or []:
        if path and Path(path).exists():
            paths.append(path)
    return paths


def fit_optical_scaler(train_records: list[MixRecord], builder: OpticalInputBuilder) -> StandardScaler:
    used_codes = sorted({rec.color_a for rec in train_records} | {rec.color_b for rec in train_records})
    values = np.stack([builder.raw_one(code) for code in used_codes], axis=0)
    return StandardScaler.fit(values)


def evaluate_cielab_mean(records: list[MixRecord], encoder: PigmentFeatureEncoder) -> dict[str, float]:
    true_lab = []
    pred_lab = []
    for rec in records:
        lab_a = np.asarray(encoder.lab_by_code[rec.color_a], dtype=np.float32)
        lab_b = np.asarray(encoder.lab_by_code[rec.color_b], dtype=np.float32)
        true_lab.append(rec.target_lab)
        pred_lab.append((lab_a + lab_b) * 0.5)
    return aggregate_metrics(np.stack(pred_lab, axis=0), np.stack(true_lab, axis=0))


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    target_scaler: StandardScaler,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, float]:
    model.eval()
    pred_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    total_loss = 0.0
    total_values = 0
    for x, y, target_lab in loader:
        x = x.to(device)
        y = y.to(device)
        pred_tensor = model(x)
        if criterion is not None:
            loss = criterion(pred_tensor, y)
            total_loss += float(loss.item()) * y.numel()
            total_values += y.numel()
        pred_norm = pred_tensor.cpu().numpy()
        pred_batches.append(target_scaler.inverse_transform(pred_norm))
        target_batches.append(target_lab.numpy())
    metrics = aggregate_metrics(np.concatenate(pred_batches, axis=0), np.concatenate(target_batches, axis=0))
    if criterion is not None:
        metrics["mse_normalized"] = total_loss / max(total_values, 1)
    return metrics


def train_baseline_model(
    name: str,
    model: nn.Module,
    train_records: list[MixRecord],
    val_records: list[MixRecord],
    test_records: list[MixRecord],
    target_scaler: StandardScaler,
    input_builder: PairInputBuilder,
    train_options: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    train_loader = DataLoader(
        PairDataset(train_records, target_scaler, input_builder),
        batch_size=train_options["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        PairDataset(val_records, target_scaler, input_builder),
        batch_size=train_options["batch_size"],
        shuffle=False,
    )
    test_loader = (
        DataLoader(
            PairDataset(test_records, target_scaler, input_builder),
            batch_size=train_options["batch_size"],
            shuffle=False,
        )
        if test_records
        else None
    )

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_options["lr"],
        weight_decay=train_options["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=train_options["lr_scheduler_patience"],
    )
    if train_options["loss_fn"] == "huber":
        criterion: nn.Module = nn.SmoothL1Loss(beta=train_options["huber_beta"])
    else:
        criterion = nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val = float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, train_options["epochs"] + 1):
        model.train()
        total_loss = 0.0
        total_values = 0
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_options["grad_clip"])
            optimizer.step()
            total_loss += float(loss.item()) * y.numel()
            total_values += y.numel()

        val_metrics = evaluate_model(model, val_loader, target_scaler, device, criterion=criterion)
        val_score = val_metrics["delta_e76_mean"]
        scheduler.step(val_score)
        history.append(
            {
                "epoch": epoch,
                "train_loss_normalized": total_loss / max(total_values, 1),
                "val_loss_normalized": val_metrics["mse_normalized"],
                "val_mae_Lab": val_metrics["mae_Lab"],
                "val_delta_e76_mean": val_score,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if val_score < best_val - train_options["min_delta"]:
            best_val = val_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if train_options["patience"] > 0 and stale_epochs >= train_options["patience"]:
            break

    model.load_state_dict(best_state)
    result: dict[str, Any] = {
        "baseline": name,
        "best_epoch": best_epoch,
        "trained_epochs": len(history),
        "train_options": train_options,
        "val": evaluate_model(model, val_loader, target_scaler, device, criterion=criterion),
        "history": history,
    }
    if test_loader is not None:
        result["test"] = evaluate_model(model, test_loader, target_scaler, device, criterion=criterion)
    else:
        result["test"] = None
    return result


def load_reference_metrics(checkpoint: str) -> dict[str, Any] | None:
    if not checkpoint:
        return None
    metrics_path = Path(checkpoint).with_name("metrics.json")
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "baseline": "reference_checkpoint",
        "best_epoch": metrics.get("best_epoch"),
        "val": metrics.get("val"),
        "test": metrics.get("test"),
    }


def flatten_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        for split in ("val", "test"):
            metrics = result.get(split)
            if not metrics:
                continue
            row = {
                "baseline": result["baseline"],
                "split": split,
                "best_epoch": result.get("best_epoch"),
            }
            for key in (
                "count",
                "mae_L",
                "mae_a",
                "mae_b",
                "mae_Lab",
                "delta_e76_mean",
                "delta_e76_median",
                "delta_e76_p95",
                "delta_e76_lt5_ratio",
            ):
                if key in metrics:
                    row[key] = metrics[key]
            rows.append(row)
    return rows


def write_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rows = flatten_results(payload["results"])
    csv_path = output_dir / "baseline_comparison.csv"
    fieldnames = [
        "baseline",
        "split",
        "best_epoch",
        "count",
        "mae_L",
        "mae_a",
        "mae_b",
        "mae_Lab",
        "delta_e76_mean",
        "delta_e76_median",
        "delta_e76_p95",
        "delta_e76_lt5_ratio",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    history_path = output_dir / "baseline_training_history.csv"
    history_fields = [
        "baseline",
        "epoch",
        "train_loss_normalized",
        "val_loss_normalized",
        "val_mae_Lab",
        "val_delta_e76_mean",
        "lr",
    ]
    with history_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        for result in payload["results"]:
            for row in result.get("history", []):
                writer.writerow({"baseline": result["baseline"], **row})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate three independent baselines: CIELAB mean, optical-only MLP, and non-symmetric MLP."
    )
    parser.add_argument("--checkpoint", default="outputs/aaa_final/best.pt", help="Checkpoint used only to reuse data split settings.")
    parser.add_argument("--output-dir", default="outputs/baselines")
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--loss-fn", choices=["mse", "huber"], default=None)
    parser.add_argument("--huber-beta", type=float, default=None)
    parser.add_argument("--lr-scheduler-patience", type=int, default=None)
    parser.add_argument("--no-reference", action="store_true", help="Do not include metrics.json next to --checkpoint.")

    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--val-csv", default=None)
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--lab-csv", default=None)
    parser.add_argument("--extra-lab-csv", nargs="*", default=None)
    parser.add_argument("--rules-csv", default=None)
    parser.add_argument("--extra-rules-csv", nargs="*", default=None)
    parser.add_argument("--spectrum-min", type=float, default=None)
    parser.add_argument("--spectrum-max", type=float, default=None)
    parser.add_argument("--spectrum-step", type=float, default=None)
    parser.add_argument("--spectrum-feature-mode", choices=["reflectance", "km", "reflectance-km"], default=None)
    parser.add_argument("--no-spectrum", action="store_true", default=None)
    parser.add_argument("--drop-input-feature", choices=["mesh", "dilution", "pigment_property"], action="append", default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    checkpoint_payload = load_checkpoint_payload(args.checkpoint)
    cfg = resolve_config(args)
    train_options = resolve_training_options(args, checkpoint_payload)
    set_seed(int(cfg["seed"]))

    train_records, val_records, test_records, lab_tables = load_record_splits(cfg)
    if not train_records or not val_records:
        raise ValueError("Train/val split produced an empty split.")
    if cfg["no_spectrum"]:
        raise ValueError("The optical-only baseline requires spectra; remove --no-spectrum.")

    encoder = build_feature_encoder(
        lab_tables,
        existing_rule_paths(cfg),
        train_records=train_records,
        use_spectrum=True,
        use_lab_features=True,
        spectrum_min=cfg["spectrum_min"],
        spectrum_max=cfg["spectrum_max"],
        spectrum_step=cfg["spectrum_step"],
        drop_input_features=cfg.get("drop_input_feature", []),
        spectrum_feature_mode=cfg["spectrum_feature_mode"],
    )
    target_scaler = StandardScaler.fit(np.stack([rec.target_lab for rec in train_records], axis=0))
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    optical_placeholder_scaler = StandardScaler(
        mean=np.zeros(3 + len(encoder.spectrum_wavelengths), dtype=np.float32),
        std=np.ones(3 + len(encoder.spectrum_wavelengths), dtype=np.float32),
    )
    optical_builder = OpticalInputBuilder(encoder, optical_placeholder_scaler)
    optical_builder.scaler = fit_optical_scaler(train_records, optical_builder)
    concat_builder = FullConcatInputBuilder(encoder)

    results: list[dict[str, Any]] = []
    if not args.no_reference:
        reference = load_reference_metrics(args.checkpoint)
        if reference is not None:
            results.append(reference)

    results.append(
        {
            "baseline": "cielab_arithmetic_mean",
            "best_epoch": 0,
            "val": evaluate_cielab_mean(val_records, encoder),
            "test": evaluate_cielab_mean(test_records, encoder) if test_records else None,
        }
    )
    results.append(
        train_baseline_model(
            "optical_only_symmetric_mlp",
            OpticalOnlySymmetricMLP(
                feature_dim=optical_builder.feature_dim,
                hidden_dim=train_options["hidden_dim"],
                embedding_dim=train_options["embedding_dim"],
                dropout=train_options["dropout"],
            ),
            train_records,
            val_records,
            test_records,
            target_scaler,
            optical_builder,
            train_options,
            device,
        )
    )
    results.append(
        train_baseline_model(
            "non_symmetric_concat_mlp",
            NonSymmetricConcatMLP(
                feature_dim=concat_builder.feature_dim,
                hidden_dim=train_options["hidden_dim"],
                dropout=train_options["dropout"],
            ),
            train_records,
            val_records,
            test_records,
            target_scaler,
            concat_builder,
            train_options,
            device,
        )
    )

    payload = {
        "config": cfg,
        "split_sizes": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "feature_dims": {
            "optical_only_per_pigment": optical_builder.feature_dim,
            "full_concat_per_pigment": concat_builder.feature_dim,
        },
        "train_options": train_options,
        "results": results,
    }
    write_outputs(Path(args.output_dir), payload)
    print(json.dumps({"output_dir": args.output_dir, "split_sizes": payload["split_sizes"], "results": flatten_results(results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
