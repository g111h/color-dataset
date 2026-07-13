from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from tqdm import tqdm

from color_mix.data import load_mix_records
from color_mix.features import PigmentFeatureEncoder, StandardScaler, parse_code, parse_pigment_formula
from color_mix.model import (
    ConcatMixMLP,
    DeltaSymmetricMixNet,
    ResidualSymmetricMixNet,
    SpectrumConcatMLP,
    SymmetricMixNet,
)
from color_mix.spectrum_lab import reflectance_to_lab, resample_spectrum_for_lab


MESH_BASE_IDS = set(range(1, 8))
DILUTION_BASE_IDS = set(range(8, 11))
RATIO_BASE_IDS = {11, 12}
DILUTION_TARGETS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
RATIO_TARGETS = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]


@dataclass(frozen=True)
class PigmentPoint:
    code: str
    color_id: str
    base_id: int
    name: str
    mesh: float
    dilution: float
    formula: str
    ratio_percent: float | None
    interpolation_axis: str
    parameter_value: float
    category: str
    lab: np.ndarray
    model_spectrum: np.ndarray
    status: str
    source_left: str
    source_right: str
    source_value_left: float
    source_value_right: float


def read_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def build_model_from_checkpoint(ckpt: dict[str, Any]) -> torch.nn.Module:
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
        model = SymmetricMixNet(**config)

    model.load_state_dict(ckpt["model_state"])
    return model


def load_single_pigment_sources(
    lab_csv: str | Path,
    encoder: PigmentFeatureEncoder,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[float]]:
    _, _, table_lab_by_code, table_spectrum_by_code, table_wavelengths = load_mix_records(
        lab_csv,
        spectrum_min=None,
        spectrum_max=None,
        spectrum_step=None,
        use_spectrum=True,
    )

    lab_by_code = dict(encoder.lab_by_code)
    spectrum_by_code = dict(encoder.spectrum_by_code)
    wavelengths = list(encoder.spectrum_wavelengths)

    if table_lab_by_code and table_spectrum_by_code and table_wavelengths:
        lab_by_code.update(table_lab_by_code)
        spectrum_by_code.update(table_spectrum_by_code)
        wavelengths = table_wavelengths

    return lab_by_code, spectrum_by_code, wavelengths


def group_source_points(
    encoder: PigmentFeatureEncoder,
    lab_by_code: dict[str, np.ndarray],
    spectrum_by_code: dict[str, np.ndarray],
    wavelengths: list[float],
    include_color_ids: set[str] | None = None,
) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for code, spectrum in spectrum_by_code.items():
        if code not in lab_by_code or code not in encoder.metadata_by_code:
            continue
        try:
            base_id, _ = parse_code(code)
        except ValueError:
            continue

        color_id = f"C{base_id}"
        if include_color_ids is not None and color_id not in include_color_ids:
            continue

        meta = encoder.metadata_by_code[code]
        mesh = _as_finite_float(meta.get("目数"))
        if mesh is None:
            continue

        formula = str(meta.get("颜料配方") or "")
        groups.setdefault(base_id, []).append(
            {
                "code": code,
                "mesh": mesh,
                "lab": np.asarray(lab_by_code[code], dtype=np.float32),
                "spectrum": np.asarray(spectrum, dtype=np.float32),
                "dilution": float(_as_finite_float(meta.get("稀释度")) or 0.0),
                "category": str(meta.get("颜料类别") or ""),
                "name": str(meta.get("颜料名称") or color_id),
                "formula": formula,
                "ratio_percent": _formula_primary_ratio(formula),
                "metadata": dict(meta),
            }
        )

    if not groups:
        raise ValueError("No single-pigment source rows with metadata, Lab, and spectrum were found.")

    expected_len = len(wavelengths)
    for base_id, rows in groups.items():
        bad = [row["code"] for row in rows if row["spectrum"].shape[0] != expected_len]
        if bad:
            raise ValueError(
                f"Spectrum length mismatch for C{base_id}: {bad[:5]} do not match {expected_len} wavelengths"
            )

    return groups


def build_interpolated_points(
    groups: dict[int, list[dict[str, Any]]],
    source_wavelengths: list[float],
    model_wavelengths: list[float],
    encoder: PigmentFeatureEncoder,
    recompute_exact_lab: bool = False,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
) -> list[PigmentPoint]:
    points: list[PigmentPoint] = []
    source_waves = np.asarray(source_wavelengths, dtype=np.float64)
    model_waves = np.asarray(model_wavelengths, dtype=np.float64)

    for base_id in sorted(groups):
        axis = _interpolation_axis(base_id)
        axis_rows = []
        for row in groups[base_id]:
            axis_value = _axis_value(row, axis)
            if axis_value is not None:
                axis_rows.append({**row, "axis_value": axis_value})
        if not axis_rows:
            continue

        merged_rows = _merge_duplicate_axis_rows(axis_rows)
        axis_values = np.asarray([row["axis_value"] for row in merged_rows], dtype=np.float64)
        spectra = np.stack([row["spectrum"] for row in merged_rows], axis=0)
        labs = np.stack([row["lab"] for row in merged_rows], axis=0)
        meshes = np.asarray([row["mesh"] for row in merged_rows], dtype=np.float64)
        dilutions = np.asarray([row["dilution"] for row in merged_rows], dtype=np.float64)

        for target_value in _target_values_for_axis(axis, axis_values):
            exact_idx = np.where(np.isclose(axis_values, float(target_value), atol=1e-6))[0]
            if exact_idx.size:
                idx = int(exact_idx[0])
                full_spectrum = spectra[idx]
                lab = (
                    _spectrum_to_lab(source_waves, full_spectrum, illuminant, observer)
                    if recompute_exact_lab
                    else labs[idx].astype(np.float32)
                )
                mesh = float(meshes[idx])
                dilution = float(dilutions[idx])
                status = "exact"
                left = right = merged_rows[idx]["code"]
                left_value = right_value = float(axis_values[idx])
                template_meta = dict(merged_rows[idx]["metadata"])
            elif len(axis_values) < 2 or target_value < axis_values.min() or target_value > axis_values.max():
                full_spectrum = spectra.mean(axis=0)
                lab = _spectrum_to_lab(source_waves, full_spectrum, illuminant, observer)
                mesh = float(meshes.mean())
                dilution = float(dilutions.mean())
                status = "constant"
                left = right = "+".join(row["code"] for row in merged_rows)
                left_value = right_value = float(axis_values.mean())
                template_meta = dict(merged_rows[0]["metadata"])
            else:
                full_spectrum = _interp_columns(axis_values, spectra, float(target_value))
                lab = _spectrum_to_lab(source_waves, full_spectrum, illuminant, observer)
                mesh = float(np.interp(float(target_value), axis_values, meshes))
                dilution = float(np.interp(float(target_value), axis_values, dilutions))
                status = "interpolated"
                left_idx = int(np.searchsorted(axis_values, float(target_value)) - 1)
                right_idx = left_idx + 1
                left = merged_rows[left_idx]["code"]
                right = merged_rows[right_idx]["code"]
                left_value = float(axis_values[left_idx])
                right_value = float(axis_values[right_idx])
                template_meta = dict(merged_rows[left_idx]["metadata"])

            if axis == "mesh":
                mesh = float(target_value)
            elif axis == "dilution":
                dilution = float(target_value)
            formula = _target_formula(template_meta.get("颜料配方"), axis, float(target_value))
            ratio_percent = float(target_value) if axis == "ratio" else None
            synthetic_code = _synthetic_code(base_id, axis, float(target_value))
            metadata = {
                **template_meta,
                "编号": synthetic_code,
                "目数": mesh,
                "稀释度": dilution,
                "颜料配方": formula,
            }
            encoder.metadata_by_code[synthetic_code] = metadata
            model_spectrum = np.interp(model_waves, source_waves, full_spectrum).astype(np.float32)
            color_id = f"C{base_id}"
            points.append(
                PigmentPoint(
                    code=synthetic_code,
                    color_id=color_id,
                    base_id=base_id,
                    name=str(metadata.get("颜料名称") or color_id),
                    mesh=mesh,
                    dilution=dilution,
                    formula=formula,
                    ratio_percent=ratio_percent,
                    interpolation_axis=axis,
                    parameter_value=float(target_value),
                    category=str(metadata.get("颜料类别") or ""),
                    lab=np.asarray(lab, dtype=np.float32),
                    model_spectrum=model_spectrum,
                    status=status,
                    source_left=left,
                    source_right=right,
                    source_value_left=left_value,
                    source_value_right=right_value,
                )
            )

    if not points:
        raise ValueError("No interpolated pigment points were generated.")
    return points


def load_training_mix_index(lab_csv: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    records, _, _, _, _ = load_mix_records(lab_csv, use_spectrum=False)
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        key = tuple(sorted((record.color_a, record.color_b)))
        index.setdefault(
            key,
            {
                "label": record.label,
                "color_a": record.color_a,
                "color_b": record.color_b,
                "lab": np.asarray(record.target_lab, dtype=np.float32),
            },
        )
    return index


def predict_table_rows(
    points: list[PigmentPoint],
    encoder: PigmentFeatureEncoder,
    model: torch.nn.Module,
    target_scaler: StandardScaler,
    ckpt: dict[str, Any],
    training_mix_index: dict[tuple[str, str], dict[str, Any]],
    device: str,
    batch_size: int,
    ordered: bool = False,
) -> list[dict[str, Any]]:
    pairs: Iterable[tuple[PigmentPoint, PigmentPoint]]
    pairs = product(points, points) if ordered else combinations_with_replacement(points, 2)
    pair_list = list(pairs)

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    lab_target_mode = str(ckpt.get("model_config", {}).get("lab_target_mode", "direct"))
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in tqdm(range(0, len(pair_list), batch_size), desc="predicting", ncols=100):
            batch_pairs = pair_list[start : start + batch_size]
            numeric = []
            for point_a, point_b in batch_pairs:
                feat_a = encoder.encode_one(point_a.code, point_a.lab, point_a.model_spectrum)["numeric"]
                feat_b = encoder.encode_one(point_b.code, point_b.lab, point_b.model_spectrum)["numeric"]
                numeric.append(np.stack([feat_a, feat_b], axis=0))

            batch = {"numeric": torch.tensor(np.stack(numeric, axis=0), dtype=torch.float32, device=dev)}
            pred_norm = model(batch).detach().cpu().numpy()
            pred_lab = target_scaler.inverse_transform(pred_norm[:, :3])

            if lab_target_mode == "residual-mean":
                baselines = np.stack([(a.lab + b.lab) * 0.5 for a, b in batch_pairs], axis=0)
                pred_lab = pred_lab + baselines

            for (point_a, point_b), lab in zip(batch_pairs, pred_lab):
                training_row = _lookup_training_mix(point_a, point_b, training_mix_index)
                if training_row is not None:
                    rows.append(
                        _make_output_row(
                            point_a,
                            point_b,
                            training_row["lab"],
                            mixed_source="training_table",
                            training_label=str(training_row["label"]),
                        )
                    )
                else:
                    rows.append(
                        _make_output_row(
                            point_a,
                            point_b,
                            lab,
                            mixed_source="model_prediction",
                            training_label="",
                        )
                    )

    return rows


def write_csv(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def generate_table(args: argparse.Namespace) -> dict[str, Any]:
    ckpt = read_checkpoint(args.checkpoint)
    encoder = PigmentFeatureEncoder.from_dict(ckpt["encoder"])
    target_scaler = StandardScaler.from_dict(ckpt["target_scaler"])
    model = build_model_from_checkpoint(ckpt)

    include_color_ids = {item.strip() for item in args.color_ids.split(",") if item.strip()} if args.color_ids else None
    lab_by_code, spectrum_by_code, source_wavelengths = load_single_pigment_sources(args.lab_csv, encoder)
    groups = group_source_points(
        encoder=encoder,
        lab_by_code=lab_by_code,
        spectrum_by_code=spectrum_by_code,
        wavelengths=source_wavelengths,
        include_color_ids=include_color_ids,
    )
    points = build_interpolated_points(
        groups=groups,
        source_wavelengths=source_wavelengths,
        model_wavelengths=encoder.spectrum_wavelengths,
        encoder=encoder,
        recompute_exact_lab=args.recompute_exact_lab,
        illuminant=args.illuminant,
        observer=args.observer,
    )
    training_mix_index = load_training_mix_index(args.lab_csv)
    rows = predict_table_rows(
        points=points,
        encoder=encoder,
        model=model,
        target_scaler=target_scaler,
        ckpt=ckpt,
        training_mix_index=training_mix_index,
        device=args.device,
        batch_size=args.batch_size,
        ordered=args.ordered,
    )
    output_path = write_csv(rows, args.output_csv)
    color_ids = sorted({point.color_id for point in points}, key=lambda value: int(value[1:]))
    summary = {
        "output_csv": str(output_path),
        "checkpoint": str(args.checkpoint),
        "lab_csv": str(args.lab_csv),
        "pigment_points": len(points),
        "rows": len(rows),
        "training_table_rows": sum(1 for row in rows if row.get("mixed_is_training_original") == 1),
        "model_prediction_rows": sum(1 for row in rows if row.get("mixed_is_training_original") == 0),
        "ordered": bool(args.ordered),
        "color_ids": color_ids,
        "generation_rules": {
            "C1-C7": "mesh integer interpolation between each color ID's min and max mesh",
            "C8-C10": "dilution interpolation at 0.02,0.03,0.04,0.05,0.06,0.07,0.08",
            "C11-C12": "formula-ratio interpolation at 20/80 through 80/20 in 10% steps",
        },
        "parameter_ranges": {
            color_id: {
                "axis": next(point.interpolation_axis for point in points if point.color_id == color_id),
                "values": [
                    _round(point.parameter_value)
                    for point in sorted(
                        [point for point in points if point.color_id == color_id],
                        key=lambda item: item.parameter_value,
                    )
                ],
            }
            for color_id in color_ids
        },
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["summary_json"] = str(summary_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a large interpolated pigment-pair Lab prediction table."
    )
    parser.add_argument("--checkpoint", default="outputs/aaa_final/best.pt")
    parser.add_argument("--lab-csv", default="data/Lab训练总表.csv")
    parser.add_argument("--output-csv", default="outputs/aaa_final/generated_interpolated_mix_table.csv")
    parser.add_argument("--summary-json", default="outputs/aaa_final/generated_interpolated_mix_table.summary.json")
    parser.add_argument("--device", default="")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--color-ids",
        default="",
        help="Optional comma-separated base color IDs, for example C1,C2,C3. Defaults to all available IDs.",
    )
    parser.add_argument("--ordered", action="store_true", help="Generate A+B and B+A separately.")
    parser.add_argument(
        "--recompute-exact-lab",
        action="store_true",
        help="Recompute Lab from spectra even for rows that already exist in the Lab table.",
    )
    parser.add_argument("--illuminant", default="D65")
    parser.add_argument("--observer", default="CIE 1931 2 Degree Standard Observer")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = generate_table(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _make_output_row(
    point_a: PigmentPoint,
    point_b: PigmentPoint,
    mixed_lab: np.ndarray,
    mixed_source: str,
    training_label: str,
) -> dict[str, Any]:
    is_training_original = 1 if mixed_source == "training_table" else 0
    return {
        **_point_output_fields("color_a", point_a),
        **_point_output_fields("color_b", point_b),
        "mixed_is_training_original": is_training_original,
        "mixed_source": mixed_source,
        "mixed_training_label": training_label,
        "mixed_L": _round(mixed_lab[0]),
        "mixed_a": _round(mixed_lab[1]),
        "mixed_b": _round(mixed_lab[2]),
    }


def _lookup_training_mix(
    point_a: PigmentPoint,
    point_b: PigmentPoint,
    training_mix_index: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    code_a = _training_source_code(point_a)
    code_b = _training_source_code(point_b)
    if code_a is None or code_b is None:
        return None
    return training_mix_index.get(tuple(sorted((code_a, code_b))))


def _training_source_code(point: PigmentPoint) -> str | None:
    if point.status != "exact":
        return None
    if point.source_left != point.source_right or "+" in point.source_left:
        return None
    return point.source_left


def _point_output_fields(prefix: str, point: PigmentPoint) -> dict[str, Any]:
    return {
        f"{prefix}_id": point.color_id,
        f"{prefix}_name": point.name,
        f"{prefix}_mesh": _round(point.mesh),
        f"{prefix}_dilution": _round(point.dilution),
        f"{prefix}_formula": point.formula,
        f"{prefix}_ratio_percent": "" if point.ratio_percent is None else _round(point.ratio_percent),
        f"{prefix}_interpolation_axis": point.interpolation_axis,
        f"{prefix}_parameter_value": _round(point.parameter_value),
        f"{prefix}_source_status": point.status,
        f"{prefix}_source_left": point.source_left,
        f"{prefix}_source_right": point.source_right,
        f"{prefix}_source_value_left": _round(point.source_value_left),
        f"{prefix}_source_value_right": _round(point.source_value_right),
        f"{prefix}_L": _round(point.lab[0]),
        f"{prefix}_a": _round(point.lab[1]),
        f"{prefix}_b": _round(point.lab[2]),
    }


def _interpolation_axis(base_id: int) -> str:
    if base_id in MESH_BASE_IDS:
        return "mesh"
    if base_id in DILUTION_BASE_IDS:
        return "dilution"
    if base_id in RATIO_BASE_IDS:
        return "ratio"
    return "mesh"


def _axis_value(row: dict[str, Any], axis: str) -> float | None:
    if axis == "mesh":
        return _as_finite_float(row.get("mesh"))
    if axis == "dilution":
        return _as_finite_float(row.get("dilution"))
    if axis == "ratio":
        return _as_finite_float(row.get("ratio_percent"))
    raise ValueError(f"Unsupported interpolation axis: {axis}")


def _target_values_for_axis(axis: str, source_values: np.ndarray) -> list[float]:
    if axis == "mesh":
        min_mesh = int(np.ceil(float(source_values.min()) - 1e-9))
        max_mesh = int(np.floor(float(source_values.max()) + 1e-9))
        return [float(value) for value in range(min_mesh, max_mesh + 1)]
    if axis == "dilution":
        return DILUTION_TARGETS.copy()
    if axis == "ratio":
        return RATIO_TARGETS.copy()
    raise ValueError(f"Unsupported interpolation axis: {axis}")


def _merge_duplicate_axis_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_value: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_value.setdefault(float(row["axis_value"]), []).append(row)

    merged = []
    for value in sorted(by_value):
        group = by_value[value]
        first = group[0]
        merged.append(
            {
                **first,
                "axis_value": value,
                "code": "+".join(row["code"] for row in group),
                "lab": np.mean(np.stack([row["lab"] for row in group], axis=0), axis=0).astype(np.float32),
                "spectrum": np.mean(np.stack([row["spectrum"] for row in group], axis=0), axis=0).astype(np.float32),
                "mesh": float(np.mean([row["mesh"] for row in group])),
                "dilution": float(np.mean([row["dilution"] for row in group])),
            }
        )
    return merged


def _synthetic_code(base_id: int, axis: str, value: float) -> str:
    if axis == "mesh":
        suffix = f"{int(round(value))}.0"
    elif axis == "dilution":
        suffix = f"{value:.2f}"
    elif axis == "ratio":
        suffix = f"{int(round(value))}"
    else:
        suffix = f"{value:g}"
    return f"C{base_id}-{suffix}"


def _target_formula(source_formula: Any, axis: str, value: float) -> str:
    text = str(source_formula or "").strip()
    if axis != "ratio" or not text:
        return text
    primary, secondary = _formula_components(text)
    return f"{primary}{int(round(value))}%+{secondary}{int(round(100.0 - value))}%"


def _formula_primary_ratio(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        composition = parse_pigment_formula(text)
    except ValueError:
        return None
    primary, _ = _formula_components(text)
    ratio = composition.get(primary)
    return None if ratio is None else float(ratio * 100.0)


def _formula_components(value: str) -> tuple[str, str]:
    composition = parse_pigment_formula(value)
    names = list(composition)
    primary = next((name for name in names if name != "花青"), names[0])
    secondary = "花青" if "花青" in composition and primary != "花青" else next(
        (name for name in names if name != primary),
        names[0],
    )
    return primary, secondary


def _interp_columns(x: np.ndarray, values: np.ndarray, target: float) -> np.ndarray:
    return np.asarray([np.interp(target, x, values[:, idx]) for idx in range(values.shape[1])], dtype=np.float32)


def _spectrum_to_lab(
    wavelengths: np.ndarray,
    spectrum: np.ndarray,
    illuminant: str,
    observer: str,
) -> np.ndarray:
    lab_wavelengths, lab_spectrum = resample_spectrum_for_lab(wavelengths, spectrum)
    return reflectance_to_lab(
        lab_wavelengths,
        lab_spectrum,
        illuminant=illuminant,
        observer=observer,
    ).astype(np.float32)


def _as_finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _round(value: Any, digits: int = 6) -> float:
    return round(float(value), digits)


if __name__ == "__main__":
    main()
