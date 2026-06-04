from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


@dataclass(frozen=True)
class MixRecord:
    color_a: str
    color_b: str
    target_lab: np.ndarray
    label: str

    @property
    def pair_key(self) -> tuple[str, str]:
        return tuple(sorted((self.color_a, self.color_b)))


def load_rules(rules_csv: str | Path) -> dict[str, dict[str, Any]]:
    df = pd.read_csv(rules_csv)
    metadata: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        item = normalize_rule_row(row.to_dict())
        code = str(item["编号"]).strip()
        metadata[code] = item
    return metadata


def load_mix_records(
    lab_csv: str | Path,
) -> tuple[list[MixRecord], dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], list[float]]:
    """Load Lab总表.csv and separate single-pigment rows from mix rows.

    Single-pigment rows such as C1-1 provide input Lab and reflectance spectrum.
    Mix rows such as C1-1+C1-1 or C1-1+C8-2 are supervised 1:1 mix samples.
    """
    df = pd.read_csv(lab_csv)
    required = {"Label", "Spectrum", "L", "a", "b", "ColorA", "ColorB"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{lab_csv} is missing required columns: {sorted(missing)}")

    records: list[MixRecord] = []
    metadata: dict[str, dict[str, Any]] = {}
    lab_by_code: dict[str, np.ndarray] = {}
    spectrum_maps_by_code: dict[str, dict[float, float]] = {}

    for _, row in df.iterrows():
        label = str(row["Label"]).strip()
        target = np.asarray([row["L"], row["a"], row["b"]], dtype=np.float32)
        color_a = parse_color_json(row["ColorA"])
        color_b = parse_color_json(row["ColorB"])
        code_a = str(color_a["编号"]).strip()
        code_b = str(color_b["编号"]).strip()
        metadata.setdefault(code_a, color_a)
        metadata.setdefault(code_b, color_b)

        if "+" not in label:
            lab_by_code[label] = target
            metadata.setdefault(label, color_a)
            spectrum_maps_by_code[label] = _spectrum_to_reflectance_map(row["Spectrum"])
            continue

        records.append(MixRecord(color_a=code_a, color_b=code_b, target_lab=target, label=label))

    if not spectrum_maps_by_code:
        raise ValueError("No single-pigment rows with spectra were found in Lab总表.csv")

    common_wavelengths = sorted(set.intersection(*(set(v) for v in spectrum_maps_by_code.values())))
    if not common_wavelengths:
        raise ValueError("No common non-null reflectance wavelengths were found across single-pigment rows")

    spectrum_by_code = {
        code: np.asarray([wave_map[w] for w in common_wavelengths], dtype=np.float32)
        for code, wave_map in spectrum_maps_by_code.items()
    }
    return records, metadata, lab_by_code, spectrum_by_code, common_wavelengths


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


def build_feature_encoder(
    lab_csv: str | Path,
    rules_csv: str | Path,
    train_records: list[MixRecord] | None = None,
) -> PigmentFeatureEncoder:
    all_records, metadata_from_lab, lab_by_code, spectrum_by_code, spectrum_wavelengths = load_mix_records(lab_csv)
    metadata = load_rules(rules_csv)
    metadata.update({code: {**metadata.get(code, {}), **meta} for code, meta in metadata_from_lab.items()})

    source_records = train_records or all_records
    used_codes = sorted({rec.color_a for rec in source_records} | {rec.color_b for rec in source_records})
    missing_lab = [code for code in used_codes if code not in lab_by_code]
    if missing_lab:
        examples = ", ".join(missing_lab[:8])
        raise ValueError(f"Missing source Lab for {len(missing_lab)} pigments: {examples}")
    missing_spectrum = [code for code in used_codes if code not in spectrum_by_code]
    if missing_spectrum:
        examples = ", ".join(missing_spectrum[:8])
        raise ValueError(f"Missing source spectrum for {len(missing_spectrum)} pigments: {examples}")

    encoder = PigmentFeatureEncoder(
        metadata_by_code=metadata,
        lab_by_code=lab_by_code,
        spectrum_by_code=spectrum_by_code,
        spectrum_wavelengths=spectrum_wavelengths,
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
        augment_swap: bool = False,
    ) -> None:
        self.records = records
        self.encoder = encoder
        self.target_scaler = target_scaler
        self.augment_swap = augment_swap

    def __len__(self) -> int:
        return len(self.records) * (2 if self.augment_swap else 1)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx % len(self.records)]
        swapped = self.augment_swap and idx >= len(self.records)
        code_a, code_b = (rec.color_b, rec.color_a) if swapped else (rec.color_a, rec.color_b)
        feat_a = self.encoder.encode_one(code_a)
        feat_b = self.encoder.encode_one(code_b)
        target = self.target_scaler.transform(rec.target_lab)
        return {
            "numeric": torch.tensor(np.stack([feat_a["numeric"], feat_b["numeric"]]), dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
        }


def make_loader(
    records: list[MixRecord],
    encoder: PigmentFeatureEncoder,
    target_scaler: StandardScaler,
    batch_size: int,
    shuffle: bool,
    augment_swap: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    dataset = MixDataset(records, encoder=encoder, target_scaler=target_scaler, augment_swap=augment_swap)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
