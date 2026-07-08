from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from color_mix.train import build_arg_parser, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the current model with the old internal pair split on Lab训练总表.csv."
    )
    parser.add_argument("--lab-csv", default="data/Lab训练总表.csv")
    parser.add_argument("--rules-csv", default="data/编号规则.csv")
    parser.add_argument("--output-dir", default="outputs/run_004_one_hot_internal_split")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--pigment-encoder", choices=["conv", "flat"], default="conv")
    parser.add_argument("--spectrum-min", type=float, default=340.0)
    parser.add_argument("--spectrum-max", type=float, default=780.0)
    parser.add_argument("--spectrum-step", type=float, default=1.0)
    parser.add_argument("--no-spectrum", action="store_true")
    parser.add_argument("--output-mode", choices=["lab", "lab-spectrum", "spectrum"], default="")
    parser.add_argument("--predict-spectrum", action="store_true")
    parser.add_argument("--target-spectrum-min", type=float, default=340.0)
    parser.add_argument("--target-spectrum-max", type=float, default=780.0)
    parser.add_argument("--target-spectrum-step", type=float, default=10.0)
    parser.add_argument("--spectrum-loss-weight", type=float, default=0.1)
    parser.add_argument("--lab-from-spectrum-loss-weight", type=float, default=0.0)
    parser.add_argument("--augment-swap", action="store_true")
    parser.add_argument("--use-legacy-pigment-id", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_parser = build_arg_parser()
    train_args = train_parser.parse_args(
        [
            "--lab-csv",
            args.lab_csv,
            "--rules-csv",
            args.rules_csv,
            "--output-dir",
            args.output_dir,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--val-ratio",
            str(args.val_ratio),
            "--test-ratio",
            str(args.test_ratio),
            "--seed",
            str(args.seed),
            "--patience",
            str(args.patience),
            "--lr",
            str(args.lr),
            "--weight-decay",
            str(args.weight_decay),
            "--dropout",
            str(args.dropout),
            "--pigment-encoder",
            args.pigment_encoder,
            "--spectrum-min",
            str(args.spectrum_min),
            "--spectrum-max",
            str(args.spectrum_max),
            "--spectrum-step",
            str(args.spectrum_step),
            "--target-spectrum-min",
            str(args.target_spectrum_min),
            "--target-spectrum-max",
            str(args.target_spectrum_max),
            "--target-spectrum-step",
            str(args.target_spectrum_step),
            "--spectrum-loss-weight",
            str(args.spectrum_loss_weight),
            "--lab-from-spectrum-loss-weight",
            str(args.lab_from_spectrum_loss_weight),
        ]
        + (["--output-mode", args.output_mode] if args.output_mode else [])
        + (["--no-spectrum"] if args.no_spectrum else [])
        + (["--predict-spectrum"] if args.predict_spectrum else [])
        + (["--augment-swap"] if args.augment_swap else [])
        + (["--use-legacy-pigment-id"] if args.use_legacy_pigment_id else [])
    )
    metrics = train(train_args)
    print(
        json.dumps(
            {
                "mode": "internal_pair_split",
                "pigment_id_encoding": "legacy_continuous" if args.use_legacy_pigment_id else "one_hot",
                "lab_csv": args.lab_csv,
                "spectrum_range": [args.spectrum_min, args.spectrum_max],
                "spectrum_step": args.spectrum_step,
                "use_spectrum": not args.no_spectrum,
                "pigment_encoder": args.pigment_encoder,
                "output_mode": args.output_mode or ("lab-spectrum" if args.predict_spectrum else "lab"),
                "predict_spectrum": args.predict_spectrum,
                "target_spectrum_range": [args.target_spectrum_min, args.target_spectrum_max],
                "target_spectrum_step": args.target_spectrum_step,
                "spectrum_loss_weight": args.spectrum_loss_weight,
                "lab_from_spectrum_loss_weight": args.lab_from_spectrum_loss_weight,
                "best_epoch": metrics["best_epoch"],
                "split_sizes": metrics["split_sizes"],
                "val": metrics["val"],
                "test": metrics["test"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
