from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .features import (
    PigmentFeatureEncoder,
    StandardScaler,
    normalize_rule_row,
    parse_color_json,
    parse_spectrum_json,
)

REFLECTANCE_RE = re.compile(r"^(?P<wavelength>\d+(?:\.\d+)?)nm_reflectance$")


@dataclass(frozen=True)
class MixRecord:
    color_a: str
    color_b: str
    target_lab: np.ndarray
    label: str
    target_spectrum: np.ndarray | None = None

    @property
    def pair_key(self) -> tuple[str, str]:
        return tuple(sorted((self.color_a, self.color_b)))


def _read_csv(path: str | Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def _as_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(path) for path in paths]


def load_rules(rules_csv: str | Path | Iterable[str | Path]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for path in _as_paths(rules_csv):
        if not path:
            continue
        df = _read_csv(path)
        for _, row in df.iterrows():
            item = normalize_rule_row(row.to_dict())
            code = str(item["编号"]).strip()
            if not code or code.lower() == "nan":
                continue
            metadata[code] = {**metadata.get(code, {}), **item}
    return metadata


def load_mix_records(
    lab_csv: str | Path,
    spectrum_min: float | None = None,
    spectrum_max: float | None = None,
    spectrum_step: float | None = 1.0,
    use_spectrum: bool = True,
    include_target_spectrum: bool = False,
    target_spectrum_min: float | None = 340.0,
    target_spectrum_max: float | None = 780.0,
    target_spectrum_step: float | None = 10.0,
) -> tuple[list[MixRecord], dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], list[float]]:
    """Load a Lab table and separate single-pigment rows from mix rows.

    Supports both historical tables with a JSON ``Spectrum`` column and the
    current wide format with columns such as ``200nm_reflectance``.
    """
    df = _read_csv(lab_csv)
    required = {"Label", "L", "a", "b", "ColorA", "ColorB"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{lab_csv} is missing required columns: {sorted(missing)}")

    needs_any_spectrum = use_spectrum or include_target_spectrum
    reflectance_columns = _find_reflectance_columns(df.columns) if needs_any_spectrum else []
    has_spectrum_json = needs_any_spectrum and "Spectrum" in df.columns
    if needs_any_spectrum and not has_spectrum_json and not reflectance_columns:
        raise ValueError(
            f"{lab_csv} must include either a Spectrum JSON column or *_reflectance wavelength columns"
        )

    records: list[MixRecord] = []
    metadata: dict[str, dict[str, Any]] = {}
    lab_by_code: dict[str, np.ndarray] = {}
    spectrum_maps_by_code: dict[str, dict[float, float]] = {}
    target_wavelengths: list[float] | None = None
    if include_target_spectrum and reflectance_columns:
        target_wavelengths = _filter_wavelengths(
            [wavelength for wavelength, _ in reflectance_columns],
            spectrum_min=target_spectrum_min,
            spectrum_max=target_spectrum_max,
            spectrum_step=target_spectrum_step,
        )
        if not target_wavelengths:
            raise ValueError(
                f"No target spectrum wavelengths were found in {lab_csv} "
                f"for range {target_spectrum_min}..{target_spectrum_max} with step {target_spectrum_step}"
            )

    for _, row in df.iterrows():
        label = str(row["Label"]).strip()
        target = np.asarray([row["L"], row["a"], row["b"]], dtype=np.float32)
        color_a = parse_color_value(row["ColorA"])
        color_b = parse_color_value(row["ColorB"])
        code_a = str(color_a["编号"]).strip()
        code_b = str(color_b["编号"]).strip()
        metadata.setdefault(code_a, color_a)
        metadata.setdefault(code_b, color_b)

        if "+" not in label:
            lab_by_code[label] = target
            metadata.setdefault(label, color_a)
            if use_spectrum:
                if has_spectrum_json:
                    spectrum_maps_by_code[label] = _spectrum_to_reflectance_map(row["Spectrum"])
                else:
                    spectrum_maps_by_code[label] = _wide_spectrum_to_corrected_reflectance_map(row, reflectance_columns)
            continue

        target_spectrum = None
        if include_target_spectrum:
            if has_spectrum_json and not reflectance_columns:
                wave_map = _spectrum_to_reflectance_map(row["Spectrum"])
                if target_wavelengths is None:
                    target_wavelengths = _filter_wavelengths(
                        sorted(wave_map),
                        spectrum_min=target_spectrum_min,
                        spectrum_max=target_spectrum_max,
                        spectrum_step=target_spectrum_step,
                    )
                    if not target_wavelengths:
                        raise ValueError(
                            f"No target spectrum wavelengths were found in {lab_csv} "
                            f"for range {target_spectrum_min}..{target_spectrum_max} with step {target_spectrum_step}"
                        )
            else:
                wave_map = _wide_spectrum_to_corrected_reflectance_map(row, reflectance_columns)
            missing_target_waves = [wavelength for wavelength in target_wavelengths or [] if wavelength not in wave_map]
            if missing_target_waves:
                examples = ", ".join(f"{w:g}" for w in missing_target_waves[:8])
                raise ValueError(f"Missing target spectrum values for {label!r} at wavelengths: {examples}")
            target_spectrum = np.asarray([wave_map[w] for w in target_wavelengths or []], dtype=np.float32)

        records.append(
            MixRecord(color_a=code_a, color_b=code_b, target_lab=target, label=label, target_spectrum=target_spectrum)
        )

    if not use_spectrum:
        return records, metadata, lab_by_code, {}, []

    if not spectrum_maps_by_code:
        raise ValueError(f"No single-pigment rows with spectra were found in {lab_csv}")

    common_wavelengths = sorted(set.intersection(*(set(v) for v in spectrum_maps_by_code.values())))
    common_wavelengths = _filter_wavelengths(
        common_wavelengths,
        spectrum_min=spectrum_min,
        spectrum_max=spectrum_max,
        spectrum_step=spectrum_step,
    )
    if not common_wavelengths:
        raise ValueError(
            f"No common non-null corrected reflectance wavelengths were found across single-pigment rows in {lab_csv} "
            f"for range {spectrum_min}..{spectrum_max} with step {spectrum_step}"
        )

    spectrum_by_code = {
        code: np.asarray([wave_map[w] for w in common_wavelengths], dtype=np.float32)
        for code, wave_map in spectrum_maps_by_code.items()
    }
    return records, metadata, lab_by_code, spectrum_by_code, common_wavelengths


def parse_color_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{"):
            return parse_color_json(text)
        if text:
            return {"编号": text}
    raise ValueError(f"Color metadata is empty or unsupported: {value!r}")


def _find_reflectance_columns(columns: Iterable[Any]) -> list[tuple[float, Any]]:
    found: list[tuple[float, Any]] = []
    for column in columns:
        match = REFLECTANCE_RE.match(str(column).strip())
        if match:
            found.append((float(match.group("wavelength")), column))
    return sorted(found, key=lambda item: item[0])


def _filter_wavelengths(
    wavelengths: list[float],
    spectrum_min: float | None,
    spectrum_max: float | None,
    spectrum_step: float | None,
) -> list[float]:
    if spectrum_min is not None and spectrum_max is not None and spectrum_min > spectrum_max:
        raise ValueError(f"spectrum_min {spectrum_min} must be <= spectrum_max {spectrum_max}")
    if spectrum_step is not None and spectrum_step <= 0:
        raise ValueError(f"spectrum_step {spectrum_step} must be > 0")

    filtered = [
        wavelength
        for wavelength in wavelengths
        if (spectrum_min is None or wavelength >= spectrum_min)
        and (spectrum_max is None or wavelength <= spectrum_max)
    ]
    if spectrum_step is None:
        return filtered

    anchor = spectrum_min if spectrum_min is not None else (filtered[0] if filtered else 0.0)
    tolerance = max(1e-6, abs(spectrum_step) * 1e-6)
    sampled: list[float] = []
    for wavelength in filtered:
        remainder = (wavelength - anchor) % spectrum_step
        if remainder <= tolerance or abs(remainder - spectrum_step) <= tolerance:
            sampled.append(wavelength)
    return sampled


def _spectrum_to_reflectance_map(value: Any) -> dict[float, float]:
    spectrum = parse_spectrum_json(value)
    reflectance_by_wave: dict[float, float] = {}
    for item in spectrum:
        reflectance = item.get("reflectance")
        wavelength = item.get("wavelength")
        if wavelength is None or reflectance is None:
            continue
        reflectance_by_wave[float(wavelength)] = float(reflectance)
    return reflectance_by_wave


def _wide_spectrum_to_corrected_reflectance_map(
    row: pd.Series,
    reflectance_columns: list[tuple[float, Any]],
) -> dict[float, float]:
    corrected_by_wave: dict[float, float] = {}
    for wavelength, reflectance_column in reflectance_columns:
        baseline_column = str(reflectance_column).replace("_reflectance", "_baseline")
        reflectance = pd.to_numeric(row[reflectance_column], errors="coerce")
        baseline = pd.to_numeric(row.get(baseline_column), errors="coerce")
        if pd.isna(reflectance) or pd.isna(baseline) or float(baseline) == 0.0:
            continue
        corrected_by_wave[wavelength] = float(reflectance) / float(baseline) * 100.0
    return corrected_by_wave


def build_feature_encoder(
    lab_csv: str | Path | Iterable[str | Path],
    rules_csv: str | Path | Iterable[str | Path],
    train_records: list[MixRecord] | None = None,
    use_legacy_pigment_id: bool = False,
    use_spectrum: bool = True,
    use_lab_features: bool = True,
    spectrum_min: float | None = None,
    spectrum_max: float | None = None,
    spectrum_step: float | None = 1.0,
    drop_input_features: list[str] | None = None,
    spectrum_feature_mode: str = "reflectance",
) -> PigmentFeatureEncoder:
    metadata = load_rules(rules_csv)
    all_records: list[MixRecord] = []
    metadata_from_lab: dict[str, dict[str, Any]] = {}
    lab_by_code: dict[str, np.ndarray] = {}
    spectrum_by_code: dict[str, np.ndarray] = {}
    spectrum_wavelengths: list[float] | None = None

    for path in _as_paths(lab_csv):
        records, table_meta, table_lab, table_spectrum, table_wavelengths = load_mix_records(
            path,
            spectrum_min=spectrum_min,
            spectrum_max=spectrum_max,
            spectrum_step=spectrum_step,
            use_spectrum=use_spectrum,
        )
        all_records.extend(records)
        metadata_from_lab.update(table_meta)
        lab_by_code.update(table_lab)
        spectrum_by_code.update(table_spectrum)
        if spectrum_wavelengths is None:
            spectrum_wavelengths = table_wavelengths
        elif spectrum_wavelengths != table_wavelengths:
            raise ValueError(
                f"Spectrum wavelengths in {path} differ from previous Lab tables. "
                "Please align wavelength columns before training."
            )

    metadata.update({code: {**metadata.get(code, {}), **meta} for code, meta in metadata_from_lab.items()})
    source_records = train_records or all_records
    used_codes = sorted({rec.color_a for rec in source_records} | {rec.color_b for rec in source_records})
    missing_lab = [code for code in used_codes if code not in lab_by_code]
    if missing_lab:
        examples = ", ".join(missing_lab[:8])
        raise ValueError(f"Missing source Lab for {len(missing_lab)} pigments: {examples}")
    if use_spectrum:
        missing_spectrum = [code for code in used_codes if code not in spectrum_by_code]
        if missing_spectrum:
            examples = ", ".join(missing_spectrum[:8])
            raise ValueError(f"Missing source spectrum for {len(missing_spectrum)} pigments: {examples}")

    encoder = PigmentFeatureEncoder(
        metadata_by_code=metadata,
        lab_by_code=lab_by_code,
        spectrum_by_code=spectrum_by_code,
        spectrum_wavelengths=spectrum_wavelengths or [],
        use_legacy_pigment_id=use_legacy_pigment_id,
        use_spectrum=use_spectrum,
        use_lab_features=use_lab_features,
        drop_input_features=drop_input_features,
        spectrum_feature_mode=spectrum_feature_mode,
    )
    encoder.fit_numeric_scaler(used_codes)
    return encoder


def split_by_pair(
    records: list[MixRecord],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[MixRecord], list[MixRecord], list[MixRecord]]:
    """Split by unordered pigment pair to avoid symmetry leakage."""
    if not 0 <= val_ratio < 1 or not 0 <= test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to < 1")

    groups: dict[tuple[str, str], list[MixRecord]] = {}
    for rec in records:
        groups.setdefault(rec.pair_key, []).append(rec)

    keys = list(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    n_total = len(keys)
    n_test = int(round(n_total * test_ratio))
    n_val = int(round(n_total * val_ratio))
    test_keys = set(keys[:n_test])
    val_keys = set(keys[n_test : n_test + n_val])

    train: list[MixRecord] = []
    val: list[MixRecord] = []
    test: list[MixRecord] = []
    for key, group in groups.items():
        if key in test_keys:
            test.extend(group)
        elif key in val_keys:
            val.extend(group)
        else:
            train.extend(group)
    return train, val, test


class MixDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        records: list[MixRecord],
        encoder: PigmentFeatureEncoder,
        target_scaler: StandardScaler,
        target_spectrum_scaler: StandardScaler | None = None,
        augment_swap: bool = False,
        lab_target_mode: str = "direct",
    ) -> None:
        if lab_target_mode not in {"direct", "residual-mean"}:
            raise ValueError(f"Unsupported lab_target_mode: {lab_target_mode!r}")
        self.records = records
        self.encoder = encoder
        self.target_scaler = target_scaler
        self.target_spectrum_scaler = target_spectrum_scaler
        self.augment_swap = augment_swap
        self.lab_target_mode = lab_target_mode

    def __len__(self) -> int:
        return len(self.records) * (2 if self.augment_swap else 1)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx % len(self.records)]
        swapped = self.augment_swap and idx >= len(self.records)
        code_a, code_b = (rec.color_b, rec.color_a) if swapped else (rec.color_a, rec.color_b)
        feat_a = self.encoder.encode_one(code_a)
        feat_b = self.encoder.encode_one(code_b)
        lab_a = np.asarray(self.encoder.lab_by_code[code_a], dtype=np.float32)
        lab_b = np.asarray(self.encoder.lab_by_code[code_b], dtype=np.float32)
        baseline_lab = (lab_a + lab_b) * 0.5
        target_raw = rec.target_lab - baseline_lab if self.lab_target_mode == "residual-mean" else rec.target_lab
        target = self.target_scaler.transform(target_raw)
        item = {
            "numeric": torch.tensor(np.stack([feat_a["numeric"], feat_b["numeric"]]), dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "target_lab": torch.tensor(rec.target_lab, dtype=torch.float32),
            "baseline_lab": torch.tensor(baseline_lab, dtype=torch.float32),
        }
        if self.target_spectrum_scaler is not None:
            if rec.target_spectrum is None:
                raise KeyError(f"Missing target spectrum for mix record {rec.label!r}")
            target_spectrum = self.target_spectrum_scaler.transform(rec.target_spectrum)
            item["target_spectrum"] = torch.tensor(target_spectrum, dtype=torch.float32)
        return item


def make_loader(
    records: list[MixRecord],
    encoder: PigmentFeatureEncoder,
    target_scaler: StandardScaler,
    batch_size: int,
    shuffle: bool,
    target_spectrum_scaler: StandardScaler | None = None,
    augment_swap: bool = False,
    num_workers: int = 0,
    lab_target_mode: str = "direct",
) -> DataLoader:
    dataset = MixDataset(
        records,
        encoder=encoder,
        target_scaler=target_scaler,
        target_spectrum_scaler=target_spectrum_scaler,
        augment_swap=augment_swap,
        lab_target_mode=lab_target_mode,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
