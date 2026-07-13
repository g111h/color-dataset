from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from color_mix.data import MixRecord, load_mix_records, split_by_pair
from color_mix.features import PigmentFeatureEncoder, StandardScaler
from color_mix.model import ConcatMixMLP, DeltaSymmetricMixNet, ResidualSymmetricMixNet, SpectrumConcatMLP, SymmetricMixNet
from color_mix.spectrum_lab import reflectance_to_lab, resample_spectrum_for_lab


def load_checkpoint_model(checkpoint_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = PigmentFeatureEncoder.from_dict(ckpt["encoder"])
    target_scaler = StandardScaler.from_dict(ckpt["target_scaler"])
    target_spectrum_scaler = (
        StandardScaler.from_dict(ckpt["target_spectrum_scaler"])
        if ckpt.get("target_spectrum_scaler") is not None
        else None
    )
    config = dict(ckpt["model_config"])
    model_type = config.pop("model", "symmetric")
    lab_target_mode = config.pop("lab_target_mode", ckpt.get("training_args", {}).get("lab_target_mode", "direct"))
    config.pop("loss_fn", None)
    config.pop("huber_beta", None)
    config.pop("spectrum_feature_mode", None)
    if model_type == "concat-mlp":
        model = ConcatMixMLP(
            numeric_dim=config["numeric_dim"],
            pair_hidden_dim=config.get("pair_hidden_dim", 128),
            dropout=config.get("dropout", 0.05),
            output_dim=config.get("output_dim", 3),
        )
    elif model_type == "spectrum-concat-mlp":
        model = SpectrumConcatMLP(
            spectrum_dim=config["spectrum_dim"],
            pair_hidden_dim=config.get("pair_hidden_dim", 128),
            dropout=config.get("dropout", 0.05),
            output_dim=config.get("output_dim"),
        )
    elif model_type == "residual-symmetric":
        model = ResidualSymmetricMixNet(
            numeric_dim=config["numeric_dim"],
            pigment_hidden_dim=config.get("pigment_hidden_dim", 64),
            pigment_output_dim=config.get("pigment_output_dim", 64),
            pair_hidden_dim=config.get("pair_hidden_dim", 128),
            dropout=config.get("dropout", 0.05),
            output_dim=config.get("output_dim", 3),
            head_type=config.get("head_type", "split"),
            residual_blocks=config.get("residual_blocks", 2),
        )
    elif model_type == "delta-symmetric":
        model = DeltaSymmetricMixNet(
            numeric_dim=config["numeric_dim"],
            pigment_hidden_dim=config.get("pigment_hidden_dim", 64),
            pigment_output_dim=config.get("pigment_output_dim", 64),
            pair_hidden_dim=config.get("pair_hidden_dim", 128),
            dropout=config.get("dropout", 0.05),
            output_dim=config.get("output_dim", 3),
            encoder_type=config.get("pigment_encoder_type", "flat"),
            metadata_dim=config.get("metadata_dim"),
            spectrum_dim=config.get("spectrum_dim", 0),
        )
    else:
        if "head_type" not in config and any(key.startswith("head.") for key in ckpt["model_state"]):
            config["head_type"] = "single"
        config.setdefault("pigment_encoder_type", "flat")
        config.pop("residual_blocks", None)
        model = SymmetricMixNet(**config)
    model.lab_target_mode = lab_target_mode
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return ckpt, model, encoder, target_scaler, target_spectrum_scaler


def load_splits_from_training_args(args: dict[str, Any]) -> dict[str, list[MixRecord]]:
    split_seed_value = args.get("split_seed")
    split_seed = int(args.get("seed", 42) if split_seed_value is None else split_seed_value)
    use_spectrum = not bool(args.get("no_spectrum", False))
    include_target_spectrum = bool(args.get("predict_spectrum", False))
    common_kwargs = dict(
        spectrum_min=args.get("spectrum_min"),
        spectrum_max=args.get("spectrum_max"),
        spectrum_step=args.get("spectrum_step", 1.0),
        use_spectrum=use_spectrum,
        include_target_spectrum=include_target_spectrum,
        target_spectrum_min=args.get("target_spectrum_min", 340.0),
        target_spectrum_max=args.get("target_spectrum_max", 780.0),
        target_spectrum_step=args.get("target_spectrum_step", 10.0),
    )
    if args.get("lab_csv"):
        lab_tables = [args["lab_csv"]] + [path for path in args.get("extra_lab_csv", []) if path]
        records: list[MixRecord] = []
        for lab_csv in lab_tables:
            table_records, *_ = load_mix_records(lab_csv, **common_kwargs)
            records.extend(table_records)
        train_records, val_records, test_records = split_by_pair(
            records,
            val_ratio=float(args.get("val_ratio", 0.15)),
            test_ratio=float(args.get("test_ratio", 0.15)),
            seed=split_seed,
        )
        return {"train": train_records, "val": val_records, "test": test_records}

    train_records, *_ = load_mix_records(args.get("train_csv", "data/Lab训练总表.csv"), **common_kwargs)
    splits = {"train": train_records, "val": [], "test": []}
    if args.get("val_csv"):
        splits["val"], *_ = load_mix_records(args["val_csv"], **common_kwargs)
    else:
        train_records, val_records, test_records = split_by_pair(
            train_records,
            val_ratio=float(args.get("val_ratio", 0.15)),
            test_ratio=float(args.get("test_ratio", 0.15)),
            seed=split_seed,
        )
        splits = {"train": train_records, "val": val_records, "test": test_records}
    if args.get("test_csv"):
        splits["test"], *_ = load_mix_records(args["test_csv"], **common_kwargs)
    return splits


def encode_batch(records: list[MixRecord], encoder: PigmentFeatureEncoder) -> torch.Tensor:
    encoded = []
    for rec in records:
        feat_a = encoder.encode_one(rec.color_a)["numeric"]
        feat_b = encoder.encode_one(rec.color_b)["numeric"]
        encoded.append(np.stack([feat_a, feat_b], axis=0))
    return torch.tensor(np.stack(encoded, axis=0), dtype=torch.float32)


def spectrum_to_lab_batch(wavelengths: list[float], spectra: np.ndarray) -> np.ndarray:
    labs = []
    for spectrum in spectra:
        lab_wavelengths, lab_spectrum = resample_spectrum_for_lab(wavelengths, spectrum)
        labs.append(reflectance_to_lab(lab_wavelengths, lab_spectrum))
    return np.asarray(labs, dtype=np.float32)


def predict_records(
    records: list[MixRecord],
    model: torch.nn.Module,
    encoder: PigmentFeatureEncoder,
    target_scaler: StandardScaler,
    target_spectrum_scaler: StandardScaler | None,
    target_spectrum_wavelengths: list[float],
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    head_type = getattr(model, "head_type", "split")
    lab_target_mode = getattr(model, "lab_target_mode", None) or "direct"
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        numeric = encode_batch(chunk, encoder).to(device)
        with torch.no_grad():
            pred_norm = model({"numeric": numeric}).cpu().numpy()
        if head_type == "spectrum":
            if target_spectrum_scaler is None:
                raise RuntimeError("Spectrum-only checkpoint is missing target_spectrum_scaler")
            pred_spectrum = target_spectrum_scaler.inverse_transform(pred_norm)
            pred_lab = spectrum_to_lab_batch(target_spectrum_wavelengths, pred_spectrum)
        else:
            pred_target = target_scaler.inverse_transform(pred_norm[:, :3])
            if lab_target_mode == "residual-mean":
                baselines = []
                for rec in chunk:
                    lab_a = np.asarray(encoder.lab_by_code[rec.color_a], dtype=np.float32)
                    lab_b = np.asarray(encoder.lab_by_code[rec.color_b], dtype=np.float32)
                    baselines.append((lab_a + lab_b) * 0.5)
                pred_lab = np.asarray(baselines, dtype=np.float32) + pred_target
            else:
                pred_lab = pred_target
            pred_spectrum = None
            if target_spectrum_scaler is not None and pred_norm.shape[1] > 3:
                pred_spectrum = target_spectrum_scaler.inverse_transform(pred_norm[:, 3:])

        for idx, rec in enumerate(chunk):
            true_lab = np.asarray(rec.target_lab, dtype=np.float32)
            lab = np.asarray(pred_lab[idx], dtype=np.float32)
            err = lab - true_lab
            row: dict[str, Any] = {
                "label": rec.label,
                "color_a": rec.color_a,
                "color_b": rec.color_b,
                "pair_key": "+".join(sorted([rec.color_a, rec.color_b])),
                "true_L": float(true_lab[0]),
                "true_a": float(true_lab[1]),
                "true_b": float(true_lab[2]),
                "pred_L": float(lab[0]),
                "pred_a": float(lab[1]),
                "pred_b": float(lab[2]),
                "err_L": float(err[0]),
                "err_a": float(err[1]),
                "err_b": float(err[2]),
                "abs_err_L": float(abs(err[0])),
                "abs_err_a": float(abs(err[1])),
                "abs_err_b": float(abs(err[2])),
                "mae_Lab": float(np.abs(err).mean()),
                "delta_e76": float(np.linalg.norm(err)),
            }
            if pred_spectrum is not None and rec.target_spectrum is not None:
                spectrum_err = np.asarray(pred_spectrum[idx], dtype=np.float32) - np.asarray(rec.target_spectrum, dtype=np.float32)
                row["spectrum_mae"] = float(np.abs(spectrum_err).mean())
                row["spectrum_rmse"] = float(math.sqrt(float(np.mean(np.square(spectrum_err)))))
            rows.append(row)
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    de = np.asarray([row["delta_e76"] for row in rows], dtype=np.float32)
    mae_lab = np.asarray([row["mae_Lab"] for row in rows], dtype=np.float32)
    delta_e76_lt5 = int(np.sum(de < 5.0))
    mae_lab_lt3 = int(np.sum(mae_lab < 3.0))
    out: dict[str, Any] = {
        "count": len(rows),
        "delta_e76_mean": float(de.mean()),
        "delta_e76_median": float(np.median(de)),
        "delta_e76_p75": float(np.percentile(de, 75)),
        "delta_e76_p95": float(np.percentile(de, 95)),
        "delta_e76_max": float(de.max()),
        "delta_e76_lt5_count": delta_e76_lt5,
        "delta_e76_lt5_percent": float(delta_e76_lt5 / len(rows) * 100.0),
        "mae_Lab_mean": float(mae_lab.mean()),
        "mae_Lab_median": float(np.median(mae_lab)),
        "mae_Lab_p75": float(np.percentile(mae_lab, 75)),
        "mae_Lab_p95": float(np.percentile(mae_lab, 95)),
        "mae_Lab_lt3_count": mae_lab_lt3,
        "mae_Lab_lt3_percent": float(mae_lab_lt3 / len(rows) * 100.0),
        "worst_samples": sorted(rows, key=lambda row: row["delta_e76"], reverse=True)[:20],
    }
    if "spectrum_mae" in rows[0]:
        spec_mae = np.asarray([row.get("spectrum_mae", np.nan) for row in rows], dtype=np.float32)
        out["spectrum_mae_mean"] = float(np.nanmean(spec_mae))
    return out


def grouped_summary(rows: list[dict[str, Any]], key_fn, min_count: int = 1) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for key in key_fn(row):
            groups[key].append(row)
    summary = []
    for key, items in groups.items():
        if len(items) < min_count:
            continue
        de = np.asarray([row["delta_e76"] for row in items], dtype=np.float32)
        summary.append(
            {
                "key": key,
                "count": len(items),
                "delta_e76_mean": float(de.mean()),
                "delta_e76_median": float(np.median(de)),
                "delta_e76_max": float(de.max()),
            }
        )
    return sorted(summary, key=lambda item: (item["delta_e76_mean"], item["count"]), reverse=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze per-sample Lab errors for a color_mix checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent / "error_analysis"
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt, model, encoder, target_scaler, target_spectrum_scaler = load_checkpoint_model(checkpoint_path, device)
    training_args = ckpt.get("training_args", {})
    splits = load_splits_from_training_args(training_args)
    target_spectrum_wavelengths = [float(v) for v in ckpt.get("target_spectrum_wavelengths", [])]

    selected = list(splits) if args.split == "all" else [args.split]
    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_delta_e76": ckpt.get("best_val_delta_e76"),
        "split_sizes": {name: len(records) for name, records in splits.items()},
        "splits": {},
    }
    for split_name in selected:
        rows = predict_records(
            splits[split_name],
            model=model,
            encoder=encoder,
            target_scaler=target_scaler,
            target_spectrum_scaler=target_spectrum_scaler,
            target_spectrum_wavelengths=target_spectrum_wavelengths,
            device=device,
            batch_size=args.batch_size,
        )
        rows = sorted(rows, key=lambda row: row["delta_e76"], reverse=True)
        write_csv(output_dir / f"per_sample_{split_name}.csv", rows)
        split_summary = aggregate(rows)
        split_summary["worst_pairs"] = grouped_summary(rows, lambda row: [row["pair_key"]])[:20]
        split_summary["worst_pigments"] = grouped_summary(rows, lambda row: [row["color_a"], row["color_b"]])[:20]
        summary["splits"][split_name] = split_summary

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
