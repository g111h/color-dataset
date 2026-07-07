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
from .model import SymmetricMixNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def delta_e76(pred_lab: np.ndarray, true_lab: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred_lab - true_lab, axis=-1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    target_scaler: StandardScaler,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    pred_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    total_loss = 0.0
    count = 0
    criterion = nn.MSELoss(reduction="sum")

    for batch in loader:
        batch = move_batch(batch, device)
        pred = model(batch)
        loss = criterion(pred, batch["target"])
        total_loss += float(loss.item())
        count += batch["target"].numel()
        pred_batches.append(pred.cpu().numpy())
        target_batches.append(batch["target"].cpu().numpy())

    pred_norm = np.concatenate(pred_batches, axis=0)
    target_norm = np.concatenate(target_batches, axis=0)
    pred_lab = target_scaler.inverse_transform(pred_norm)
    target_lab = target_scaler.inverse_transform(target_norm)
    abs_err = np.abs(pred_lab - target_lab)
    de = delta_e76(pred_lab, target_lab)

    return {
        "mse_normalized": total_loss / max(count, 1),
        "mae_L": float(abs_err[:, 0].mean()),
        "mae_a": float(abs_err[:, 1].mean()),
        "mae_b": float(abs_err[:, 2].mean()),
        "mae_Lab": float(abs_err.mean()),
        "delta_e76_mean": float(de.mean()),
        "delta_e76_median": float(np.median(de)),
        "delta_e76_p95": float(np.percentile(de, 95)),
    }


def _existing_rule_paths(args: argparse.Namespace) -> list[str]:
    paths = [args.rules_csv]
    for path in args.extra_rules_csv or []:
        if path and Path(path).exists():
            paths.append(path)
    return paths


def _load_record_splits(args: argparse.Namespace) -> tuple[list[Any], list[Any], list[Any], list[str]]:
    if args.lab_csv:
        records, _, _, _, _ = load_mix_records(
            args.lab_csv,
            spectrum_min=args.spectrum_min,
            spectrum_max=args.spectrum_max,
            spectrum_step=args.spectrum_step,
            use_spectrum=not args.no_spectrum,
        )
        train_records, val_records, test_records = split_by_pair(
            records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
        )
        return train_records, val_records, test_records, [args.lab_csv]

    train_records, _, _, _, _ = load_mix_records(
        args.train_csv,
        spectrum_min=args.spectrum_min,
        spectrum_max=args.spectrum_max,
        spectrum_step=args.spectrum_step,
        use_spectrum=not args.no_spectrum,
    )
    if not args.val_csv:
        train_records, val_records, test_records = split_by_pair(
            train_records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
        )
        return train_records, val_records, test_records, [args.train_csv]

    val_records, _, _, _, _ = load_mix_records(
        args.val_csv,
        spectrum_min=args.spectrum_min,
        spectrum_max=args.spectrum_max,
        spectrum_step=args.spectrum_step,
        use_spectrum=not args.no_spectrum,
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
        )
        lab_tables.append(args.test_csv)
    return train_records, val_records, test_records, lab_tables


def train(args: argparse.Namespace) -> dict[str, Any]:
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
    )
    target_scaler = StandardScaler.fit(np.stack([rec.target_lab for rec in train_records], axis=0))

    train_loader = make_loader(
        train_records,
        encoder,
        target_scaler,
        batch_size=args.batch_size,
        shuffle=True,
        augment_swap=args.augment_swap,
        num_workers=args.num_workers,
    )
    val_loader = make_loader(val_records, encoder, target_scaler, batch_size=args.batch_size, shuffle=False)
    test_loader = None
    if test_records:
        test_loader = make_loader(test_records, encoder, target_scaler, batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = SymmetricMixNet(
        numeric_dim=encoder.numeric_dim,
        pigment_hidden_dim=args.pigment_hidden_dim,
        pigment_output_dim=args.pigment_output_dim,
        pair_hidden_dim=args.pair_hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    criterion = nn.MSELoss()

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
            loss = criterion(pred, batch["target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += float(loss.item()) * batch["target"].shape[0]
            train_count += batch["target"].shape[0]

        val_metrics = evaluate(model, val_loader, target_scaler, device)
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
                args=args,
                split_sizes=split_sizes,
                best_epoch=best_epoch,
                best_val_delta_e76=best_val,
            )
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            break

    checkpoint = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    val_metrics = evaluate(model, val_loader, target_scaler, device)
    test_metrics = evaluate(model, test_loader, target_scaler, device) if test_loader is not None else None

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
            "numeric_dim": encoder.numeric_dim,
            "pigment_hidden_dim": args.pigment_hidden_dim,
            "pigment_output_dim": args.pigment_output_dim,
            "pair_hidden_dim": args.pair_hidden_dim,
            "dropout": args.dropout,
        },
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
    parser.add_argument("--lab-csv", default="", help="Legacy mode: split one Lab table into train/val/test by pigment pair.")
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
    parser.add_argument("--device", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pigment-hidden-dim", type=int, default=64)
    parser.add_argument("--pigment-output-dim", type=int, default=64)
    parser.add_argument("--pair-hidden-dim", type=int, default=128)
    parser.add_argument("--spectrum-min", type=float, default=340.0, help="Minimum reflectance wavelength to use, inclusive.")
    parser.add_argument("--spectrum-max", type=float, default=780.0, help="Maximum reflectance wavelength to use, inclusive.")
    parser.add_argument("--spectrum-step", type=float, default=1.0, help="Reflectance wavelength sampling interval in nm.")
    parser.add_argument("--no-spectrum", action="store_true", help="Do not include reflectance spectrum features.")
    parser.add_argument("--dropout", type=float, default=0.05)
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
