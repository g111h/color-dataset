from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


CODE_RE = re.compile(r"^C(?P<base>\d+)-(?P<kind>\d+(?:\.\d+)?)$")


def parse_code(code: str) -> tuple[int, float]:
    """Parse a pigment code like C12-4 or C1-2.6 into base id and kind id."""
    match = CODE_RE.match(str(code).strip())
    if not match:
        raise ValueError(f"Invalid pigment code: {code!r}")
    return int(match.group("base")), float(match.group("kind"))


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
    scale_mask: np.ndarray | None = None

    @classmethod
    def fit(cls, values: np.ndarray, scale_mask: np.ndarray | None = None) -> "StandardScaler":
        arr = np.asarray(values, dtype=np.float32)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        if scale_mask is not None:
            mask = np.asarray(scale_mask, dtype=bool)
            if mask.shape != mean.shape:
                raise ValueError(f"scale_mask shape {mask.shape} does not match feature shape {mean.shape}")
            mean = np.where(mask, mean, 0.0)
            std = np.where(mask, std, 1.0)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32), scale_mask=scale_mask)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32) * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        payload = {"mean": self.mean.tolist(), "std": self.std.tolist()}
        if self.scale_mask is not None:
            payload["scale_mask"] = np.asarray(self.scale_mask, dtype=bool).tolist()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StandardScaler":
        scale_mask = payload.get("scale_mask")
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
            scale_mask=np.asarray(scale_mask, dtype=bool) if scale_mask is not None else None,
        )


class PigmentFeatureEncoder:
    """Encode each pigment as Lab/metadata numeric features plus reflectance spectrum."""

    lab_feature_names = ["L", "a", "b"]
    non_lab_continuous_feature_names = ["mesh", "dilution", "pigment_property"]
    legacy_base_feature_names = ["L", "a", "b", "mesh", "dilution", "pigment_id", "pigment_property"]
    legacy_no_lab_base_feature_names = ["mesh", "dilution", "pigment_id", "pigment_property"]

    def __init__(
        self,
        metadata_by_code: dict[str, dict[str, Any]],
        lab_by_code: dict[str, np.ndarray],
        spectrum_by_code: dict[str, np.ndarray],
        spectrum_wavelengths: list[float],
        numeric_scaler: StandardScaler | None = None,
        pigment_base_ids: list[int] | None = None,
        use_legacy_pigment_id: bool = False,
        use_spectrum: bool = True,
        use_lab_features: bool = True,
    ) -> None:
        self.metadata_by_code = metadata_by_code
        self.lab_by_code = lab_by_code
        self.spectrum_by_code = spectrum_by_code
        self.spectrum_wavelengths = spectrum_wavelengths
        self.numeric_scaler = numeric_scaler
        self.use_legacy_pigment_id = use_legacy_pigment_id
        self.use_spectrum = use_spectrum
        self.use_lab_features = use_lab_features
        self.pigment_base_ids = pigment_base_ids or self._derive_pigment_base_ids()
        self._pigment_base_to_index = {base_id: idx for idx, base_id in enumerate(self.pigment_base_ids)}

    @property
    def continuous_feature_names(self) -> list[str]:
        if self.use_lab_features:
            return self.lab_feature_names + self.non_lab_continuous_feature_names
        return self.non_lab_continuous_feature_names

    @property
    def pigment_feature_names(self) -> list[str]:
        if self.use_legacy_pigment_id:
            return ["pigment_id"]
        return [f"pigment_C{base_id}" for base_id in self.pigment_base_ids]

    @property
    def base_feature_names(self) -> list[str]:
        if self.use_legacy_pigment_id:
            return self.legacy_base_feature_names if self.use_lab_features else self.legacy_no_lab_base_feature_names
        return self.continuous_feature_names + self.pigment_feature_names

    @property
    def feature_names(self) -> list[str]:
        if not self.use_spectrum:
            return self.base_feature_names
        return self.base_feature_names + [f"reflectance_{w:g}nm" for w in self.spectrum_wavelengths]

    @property
    def numeric_dim(self) -> int:
        return len(self.feature_names)

    @property
    def feature_scale_mask(self) -> np.ndarray:
        if self.use_legacy_pigment_id:
            return np.ones(self.numeric_dim, dtype=bool)
        mask = [True] * len(self.continuous_feature_names)
        mask.extend([False] * len(self.pigment_base_ids))
        if self.use_spectrum:
            mask.extend([True] * len(self.spectrum_wavelengths))
        return np.asarray(mask, dtype=bool)

    def fit_numeric_scaler(self, codes: list[str] | None = None) -> None:
        codes = codes or sorted(self.metadata_by_code)
        values = [self.raw_numeric_features(code) for code in codes]
        self.numeric_scaler = StandardScaler.fit(np.stack(values, axis=0), scale_mask=self.feature_scale_mask)

    def raw_numeric_features(
        self,
        code: str,
        lab_override: np.ndarray | None = None,
        spectrum_override: np.ndarray | None = None,
    ) -> np.ndarray:
        meta = self.metadata_by_code[code]
        lab = np.asarray(lab_override if lab_override is not None else self.lab_by_code[code], dtype=np.float32)
        mesh = float(meta.get("目数", 0.0))
        dilution = float(meta.get("稀释度", 0.0))
        pigment_id, _ = parse_code(code)
        material = pigment_property(meta.get("颜料类别", ""))
        if self.use_legacy_pigment_id:
            if self.use_lab_features:
                base = np.asarray([lab[0], lab[1], lab[2], mesh, dilution, pigment_id, material], dtype=np.float32)
            else:
                base = np.asarray([mesh, dilution, pigment_id, material], dtype=np.float32)
        else:
            one_hot = np.zeros(len(self.pigment_base_ids), dtype=np.float32)
            try:
                one_hot[self._pigment_base_to_index[pigment_id]] = 1.0
            except KeyError as exc:
                raise KeyError(f"Pigment base C{pigment_id} is missing from pigment_base_ids") from exc
            if self.use_lab_features:
                continuous = np.asarray([lab[0], lab[1], lab[2], mesh, dilution, material], dtype=np.float32)
            else:
                continuous = np.asarray([mesh, dilution, material], dtype=np.float32)
            base = np.concatenate([continuous, one_hot], axis=0)
        if not self.use_spectrum:
            return base
        spectrum = np.asarray(
            spectrum_override if spectrum_override is not None else self.spectrum_by_code[code], dtype=np.float32
        )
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
        if self.use_spectrum and spectrum_override is None and code not in self.spectrum_by_code:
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
            "pigment_base_ids": self.pigment_base_ids,
            "use_legacy_pigment_id": self.use_legacy_pigment_id,
            "use_spectrum": self.use_spectrum,
            "use_lab_features": self.use_lab_features,
            "numeric_scaler": self.numeric_scaler.to_dict(),
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PigmentFeatureEncoder":
        feature_names = payload.get("feature_names", [])
        use_legacy_pigment_id = payload.get(
            "use_legacy_pigment_id",
            "pigment_id" in feature_names and "pigment_base_ids" not in payload,
        )
        use_spectrum = payload.get(
            "use_spectrum",
            any(str(name).startswith("reflectance_") for name in feature_names)
            or bool(payload.get("spectrum_wavelengths")),
        )
        return cls(
            metadata_by_code=payload["metadata_by_code"],
            lab_by_code={k: np.asarray(v, dtype=np.float32) for k, v in payload["lab_by_code"].items()},
            spectrum_by_code={k: np.asarray(v, dtype=np.float32) for k, v in payload["spectrum_by_code"].items()},
            spectrum_wavelengths=[float(v) for v in payload["spectrum_wavelengths"]],
            numeric_scaler=StandardScaler.from_dict(payload["numeric_scaler"]),
            pigment_base_ids=[int(v) for v in payload.get("pigment_base_ids", [])] or None,
            use_legacy_pigment_id=bool(use_legacy_pigment_id),
            use_spectrum=bool(use_spectrum),
            use_lab_features=bool(payload.get("use_lab_features", True)),
        )

    def _derive_pigment_base_ids(self) -> list[int]:
        base_ids: set[int] = set()
        for code in self.metadata_by_code:
            try:
                base_id, _ = parse_code(code)
            except ValueError:
                continue
            base_ids.add(base_id)
        return sorted(base_ids)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
