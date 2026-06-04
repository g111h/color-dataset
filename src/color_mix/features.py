from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


CODE_RE = re.compile(r"^C(?P<base>\d+)-(?P<kind>\d+)$")


def parse_code(code: str) -> tuple[int, int]:
    """Parse a pigment code like C12-4 into base id and kind id."""
    match = CODE_RE.match(str(code).strip())
    if not match:
        raise ValueError(f"Invalid pigment code: {code!r}")
    return int(match.group("base")), int(match.group("kind"))


def pigment_property(category: str) -> float:
    """Encode pigment material property as requested: plant=1, mineral=0."""
    text = str(category)
    if "植物" in text:
        return 1.0
    if "矿物" in text:
        return 0.0
    return 0.0


def parse_color_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Color metadata is empty or not a JSON string: {value!r}")
    return json.loads(value)


def parse_spectrum_json(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Spectrum is empty or not a JSON string: {value!r}")
    return json.loads(value)


def normalize_rule_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize column names from 编号规则.csv to the same keys used by ColorA/B JSON."""
    return {
        "编号": row.get("编号"),
        "颜料类别": row.get("颜料类别"),
        "颜料名称": row.get("颜料名称"),
        "目数": row.get("目数", row.get("目数（#）")),
        "单价": row.get("单价", row.get("单价（元/克）")),
        "胶水比例": row.get("胶水比例", row.get("胶水比例（胶：水）")),
        "调胶温度": row.get("调胶温度"),
        "调胶比": row.get("调胶比", row.get("调胶比（颜料：胶）")),
        "稀释度": row.get("稀释度", row.get("稀释度(颜料：稀释总液)")),
        "颜料配方": row.get("颜料配方"),
    }


@dataclass
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScaler":
        arr = np.asarray(values, dtype=np.float32)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32) * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StandardScaler":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


class PigmentFeatureEncoder:
    """Encode each pigment as Lab/metadata numeric features plus reflectance spectrum."""

    base_feature_names = ["L", "a", "b", "mesh", "dilution", "pigment_id", "pigment_property"]

    def __init__(
        self,
        metadata_by_code: dict[str, dict[str, Any]],
        lab_by_code: dict[str, np.ndarray],
        spectrum_by_code: dict[str, np.ndarray],
        spectrum_wavelengths: list[float],
        numeric_scaler: StandardScaler | None = None,
    ) -> None:
        self.metadata_by_code = metadata_by_code
        self.lab_by_code = lab_by_code
        self.spectrum_by_code = spectrum_by_code
        self.spectrum_wavelengths = spectrum_wavelengths
        self.numeric_scaler = numeric_scaler

    @property
    def feature_names(self) -> list[str]:
        return self.base_feature_names + [f"reflectance_{w:g}nm" for w in self.spectrum_wavelengths]

    @property
    def numeric_dim(self) -> int:
        return len(self.feature_names)

    def fit_numeric_scaler(self, codes: list[str] | None = None) -> None:
        codes = codes or sorted(self.metadata_by_code)
        values = [self.raw_numeric_features(code) for code in codes]
        self.numeric_scaler = StandardScaler.fit(np.stack(values, axis=0))

    def raw_numeric_features(
        self,
        code: str,
        lab_override: np.ndarray | None = None,
        spectrum_override: np.ndarray | None = None,
    ) -> np.ndarray:
        meta = self.metadata_by_code[code]
        lab = np.asarray(lab_override if lab_override is not None else self.lab_by_code[code], dtype=np.float32)
        spectrum = np.asarray(
            spectrum_override if spectrum_override is not None else self.spectrum_by_code[code], dtype=np.float32
        )
        mesh = float(meta.get("目数", 0.0))
        dilution = float(meta.get("稀释度", 0.0))
        pigment_id, _ = parse_code(code)
        material = pigment_property(meta.get("颜料类别", ""))
        base = np.asarray([lab[0], lab[1], lab[2], mesh, dilution, pigment_id, material], dtype=np.float32)
        return np.concatenate([base, spectrum.astype(np.float32)], axis=0)

    def encode_one(
        self,
        code: str,
        lab_override: np.ndarray | None = None,
        spectrum_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if code not in self.metadata_by_code:
            raise KeyError(f"Unknown pigment code {code!r}. Check 编号规则.csv or ColorA/ColorB metadata.")
        if lab_override is None and code not in self.lab_by_code:
            raise KeyError(f"Missing Lab for pigment {code!r}. Expected a single-pigment row like {code}.")
        if spectrum_override is None and code not in self.spectrum_by_code:
            raise KeyError(f"Missing spectrum for pigment {code!r}. Expected a single-pigment row like {code}.")
        if self.numeric_scaler is None:
            raise RuntimeError("numeric_scaler is not fitted")

        numeric = self.numeric_scaler.transform(self.raw_numeric_features(code, lab_override, spectrum_override))
        return {"numeric": numeric.astype(np.float32)}

    def to_dict(self) -> dict[str, Any]:
        if self.numeric_scaler is None:
            raise RuntimeError("numeric_scaler is not fitted")
        serializable_meta = {
            code: {key: _json_safe(value) for key, value in meta.items()}
            for code, meta in self.metadata_by_code.items()
        }
        return {
            "metadata_by_code": serializable_meta,
            "lab_by_code": {code: np.asarray(lab).tolist() for code, lab in self.lab_by_code.items()},
            "spectrum_by_code": {code: np.asarray(spec).tolist() for code, spec in self.spectrum_by_code.items()},
            "spectrum_wavelengths": self.spectrum_wavelengths,
            "numeric_scaler": self.numeric_scaler.to_dict(),
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PigmentFeatureEncoder":
        return cls(
            metadata_by_code=payload["metadata_by_code"],
            lab_by_code={k: np.asarray(v, dtype=np.float32) for k, v in payload["lab_by_code"].items()},
            spectrum_by_code={k: np.asarray(v, dtype=np.float32) for k, v in payload["spectrum_by_code"].items()},
            spectrum_wavelengths=[float(v) for v in payload["spectrum_wavelengths"]],
            numeric_scaler=StandardScaler.from_dict(payload["numeric_scaler"]),
        )


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
