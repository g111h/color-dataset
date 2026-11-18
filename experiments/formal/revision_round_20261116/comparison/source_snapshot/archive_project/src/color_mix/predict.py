from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .features import PigmentFeatureEncoder, StandardScaler
from .model import ConcatMixMLP, DeltaSymmetricMixNet, ResidualSymmetricMixNet, SpectrumConcatMLP, SymmetricMixNet
from .spectrum_lab import reflectance_to_lab, resample_spectrum_for_lab


def build_single_batch(
    encoder: PigmentFeatureEncoder,
    color_a: str,
    color_b: str,
    lab_a: list[float] | None,
    lab_b: list[float] | None,
    spectrum_a: list[float] | None = None,
    spectrum_b: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    feat_a = encoder.encode_one(
        color_a,
        np.asarray(lab_a, dtype=np.float32) if lab_a else None,
        np.asarray(spectrum_a, dtype=np.float32) if spectrum_a else None,
    )
    feat_b = encoder.encode_one(
        color_b,
        np.asarray(lab_b, dtype=np.float32) if lab_b else None,
        np.asarray(spectrum_b, dtype=np.float32) if spectrum_b else None,
    )
    numeric = np.stack([[feat_a["numeric"], feat_b["numeric"]]], axis=0)
    return {"numeric": torch.tensor(numeric, dtype=torch.float32)}


@torch.no_grad()
def predict_lab(
    checkpoint_path: str | Path,
    color_a: str,
    color_b: str,
    lab_a: list[float] | None = None,
    lab_b: list[float] | None = None,
    spectrum_a: list[float] | None = None,
    spectrum_b: list[float] | None = None,
    device: str = "",
) -> np.ndarray:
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
    config.pop("lab_target_mode", None)
    config.pop("loss_fn", None)
    config.pop("huber_beta", None)
    config.pop("spectrum_feature_mode", None)
    config.pop("delta_e_loss_weight", None)
    config.pop("drop_input_features", None)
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
        config.pop("drop_input_features", None)
        model = SymmetricMixNet(**config)
    model.load_state_dict(ckpt["model_state"])

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    batch = build_single_batch(encoder, color_a, color_b, lab_a, lab_b, spectrum_a, spectrum_b)
    batch = {key: value.to(dev) for key, value in batch.items()}
    pred_norm = model(batch).cpu().numpy()
    if config.get("head_type") == "spectrum":
        if target_spectrum_scaler is None:
            raise RuntimeError("Spectrum-only checkpoint is missing target_spectrum_scaler")
        wavelengths = ckpt.get("target_spectrum_wavelengths") or []
        if not wavelengths:
            raise RuntimeError("Spectrum-only checkpoint is missing target_spectrum_wavelengths")
        pred_spectrum = target_spectrum_scaler.inverse_transform(pred_norm)[0]
        lab_wavelengths, lab_spectrum = resample_spectrum_for_lab(wavelengths, pred_spectrum)
        return reflectance_to_lab(lab_wavelengths, lab_spectrum)

    return target_scaler.inverse_transform(pred_norm[:, :3])[0]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict Lab for a 1:1 pigment mixture.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lab-csv", default="data/Lab总表.csv", help="Kept for CLI compatibility; checkpoint stores Lab metadata.")
    parser.add_argument("--rules-csv", default="data/编号规则.csv", help="Kept for CLI compatibility; checkpoint stores rule metadata.")
    parser.add_argument("--color-a", required=True)
    parser.add_argument("--color-b", required=True)
    parser.add_argument("--lab-a", nargs=3, type=float, default=None)
    parser.add_argument("--lab-b", nargs=3, type=float, default=None)
    parser.add_argument("--spectrum-a", nargs="+", type=float, default=None, help="Optional reflectance vector matching checkpoint wavelengths.")
    parser.add_argument("--spectrum-b", nargs="+", type=float, default=None, help="Optional reflectance vector matching checkpoint wavelengths.")
    parser.add_argument("--device", default="")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    pred = predict_lab(
        checkpoint_path=args.checkpoint,
        color_a=args.color_a,
        color_b=args.color_b,
        lab_a=args.lab_a,
        lab_b=args.lab_b,
        spectrum_a=args.spectrum_a,
        spectrum_b=args.spectrum_b,
        device=args.device,
    )
    print(json.dumps({"color_a": args.color_a, "color_b": args.color_b, "predicted_Lab": pred.tolist()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
