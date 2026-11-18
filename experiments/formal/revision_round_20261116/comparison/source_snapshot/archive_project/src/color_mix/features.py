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


def parse_pigment_formula(value: Any) -> dict[str, float]:
    """Parse a formula such as 胭脂20%+花青80% into normalized weights."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Pigment formula is empty")
    text = str(value).strip()
    if not text:
        raise ValueError("Pigment formula is empty")

    composition: dict[str, float] = {}
    for raw_term in re.split(r"[+＋]", text):
        match = re.fullmatch(
            r"[ ]*(?P<name>.+?)[ ]*(?P<percent>[0-9]+(?:[.][0-9]+)?)[ ]*[%％][ ]*",
            raw_term,
        )
        if not match:
            raise ValueError(f"Invalid pigment formula term {raw_term!r} in {text!r}")
        name = match.group("name").strip()
        weight = float(match.group("percent")) / 100.0
        composition[name] = composition.get(name, 0.0) + weight

    total = sum(composition.values())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"Pigment formula percentages must sum to 100%, got {total * 100:g}% in {text!r}"
        )
    return composition


def pigment_property(category: str) -> float:
    """Encode material category from 编号规则.csv: non-mineral=1, mineral=0."""
    text = str(category)
    if "植物" in text or "有机" in text or "墨" in text:
        return 1.0
    if "矿物" in text:
        return 0.0
    return 0.0


SPECTRUM_FEATURE_MODES = {"reflectance", "km", "reflectance-km"}


def reflectance_percent_to_kubelka_munk(reflectance_percent: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    """Convert percent reflectance to Kubelka-Munk K/S values."""
    reflectance = np.asarray(reflectance_percent, dtype=np.float32) / 100.0
    reflectance = np.clip(reflectance, epsilon, None)
    return np.square(1.0 - reflectance) / (2.0 * reflectance)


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
        pigment_component_names: list[str] | None = None,
        use_legacy_pigment_id: bool = False,
        use_spectrum: bool = True,
        use_lab_features: bool = True,
        drop_input_features: list[str] | None = None,
        spectrum_feature_mode: str = "reflectance",
    ) -> None:
        if spectrum_feature_mode not in SPECTRUM_FEATURE_MODES:
            raise ValueError(
                f"spectrum_feature_mode must be one of {sorted(SPECTRUM_FEATURE_MODES)}, "
                f"got {spectrum_feature_mode!r}"
            )
        self.spectrum_feature_mode = spectrum_feature_mode
        valid_drop_features = set(self.non_lab_continuous_feature_names)
        self.drop_input_features = sorted(set(drop_input_features or []))
        unknown_drop_features = set(self.drop_input_features) - valid_drop_features
        if unknown_drop_features:
            raise ValueError(f"Unsupported drop_input_features: {sorted(unknown_drop_features)}")
        self.metadata_by_code = metadata_by_code
        self.lab_by_code = lab_by_code
        self.spectrum_by_code = spectrum_by_code
        self.spectrum_wavelengths = spectrum_wavelengths
        self.numeric_scaler = numeric_scaler
        self.use_legacy_pigment_id = use_legacy_pigment_id
        self.use_spectrum = use_spectrum
        self.use_lab_features = use_lab_features
        if pigment_base_ids is not None and pigment_component_names is not None:
            raise ValueError("Specify either pigment_base_ids or pigment_component_names, not both")
        if self.use_legacy_pigment_id:
            self.pigment_base_ids = pigment_base_ids or self._derive_pigment_base_ids()
            self.pigment_component_names: list[str] = []
        elif pigment_component_names is not None:
            self.pigment_base_ids = []
            self.pigment_component_names = list(pigment_component_names)
        elif pigment_base_ids is not None:
            # Backward-compatible C-number one-hot mode for old checkpoints.
            self.pigment_base_ids = list(pigment_base_ids)
            self.pigment_component_names = []
        else:
            # Default training uses the original C-number one-hot encoding.
            self.pigment_base_ids = self._derive_pigment_base_ids()
            self.pigment_component_names = []
        self._pigment_base_to_index = {base_id: idx for idx, base_id in enumerate(self.pigment_base_ids)}
        self._pigment_component_to_index = {
            name: idx for idx, name in enumerate(self.pigment_component_names)
        }

    @property
    def metadata_feature_names(self) -> list[str]:
        return [
            name
            for name in self.non_lab_continuous_feature_names
            if name not in self.drop_input_features
        ]

    @property
    def continuous_feature_names(self) -> list[str]:
        if self.use_lab_features:
            return self.lab_feature_names + self.metadata_feature_names
        return self.metadata_feature_names

    @property
    def pigment_feature_names(self) -> list[str]:
        if self.use_legacy_pigment_id:
            return ["pigment_id"]
        if self.pigment_component_names:
            return [f"pigment_{name}" for name in self.pigment_component_names]
        return [f"pigment_C{base_id}" for base_id in self.pigment_base_ids]

    @property
    def pigment_id_dim(self) -> int:
        if self.use_legacy_pigment_id:
            return 1
        return len(self.pigment_component_names) or len(self.pigment_base_ids)

    @property
    def base_feature_names(self) -> list[str]:
        if self.use_legacy_pigment_id:
            return self.legacy_base_feature_names if self.use_lab_features else self.legacy_no_lab_base_feature_names
        return self.continuous_feature_names + self.pigment_feature_names

    @property
    def spectrum_feature_names(self) -> list[str]:
        if not self.use_spectrum:
            return []
        reflectance_names = [f"reflectance_{w:g}nm" for w in self.spectrum_wavelengths]
        km_names = [f"km_{w:g}nm" for w in self.spectrum_wavelengths]
        if self.spectrum_feature_mode == "reflectance":
            return reflectance_names
        if self.spectrum_feature_mode == "km":
            return km_names
        return reflectance_names + km_names

    @property
    def spectrum_feature_dim(self) -> int:
        return len(self.spectrum_feature_names)

    @property
    def feature_names(self) -> list[str]:
        if not self.use_spectrum:
            return self.base_feature_names
        return self.base_feature_names + self.spectrum_feature_names

    @property
    def numeric_dim(self) -> int:
        return len(self.feature_names)

    @property
    def feature_scale_mask(self) -> np.ndarray:
        if self.use_legacy_pigment_id:
            return np.ones(self.numeric_dim, dtype=bool)
        mask = [True] * len(self.continuous_feature_names)
        mask.extend([False] * self.pigment_id_dim)
        if self.use_spectrum:
            mask.extend([True] * self.spectrum_feature_dim)
        return np.asarray(mask, dtype=bool)

    def fit_numeric_scaler(self, codes: list[str] | None = None) -> None:
        codes = codes or sorted(self.metadata_by_code)
        values = [self.raw_numeric_features(code) for code in codes]
        self.numeric_scaler = StandardScaler.fit(np.stack(values, axis=0), scale_mask=self.feature_scale_mask)

    def transform_spectrum_features(self, spectrum_percent: np.ndarray) -> np.ndarray:
        reflectance = np.asarray(spectrum_percent, dtype=np.float32)
        km = reflectance_percent_to_kubelka_munk(reflectance)
        if self.spectrum_feature_mode == "reflectance":
            return reflectance
        if self.spectrum_feature_mode == "km":
            return km.astype(np.float32)
        return np.concatenate([reflectance, km.astype(np.float32)], axis=0)

    def raw_numeric_features(
        self,
        code: str,
        lab_override: np.ndarray | None = None,
        spectrum_override: np.ndarray | None = None,
    ) -> np.ndarray:
        meta = self.metadata_by_code[code]
        lab = np.asarray(lab_override if lab_override is not None else self.lab_by_code[code], dtype=np.float32)
        metadata_values = {
            "mesh": float(meta.get("目数", 0.0)),
            "dilution": float(meta.get("稀释度", 0.0)),
            "pigment_property": pigment_property(meta.get("颜料类别", "")),
        }
        pigment_id, _ = parse_code(code)
        metadata_features = [metadata_values[name] for name in self.metadata_feature_names]
        if self.use_legacy_pigment_id:
            legacy_features = []
            if self.use_lab_features:
                legacy_features.extend([lab[0], lab[1], lab[2]])
            legacy_features.extend(metadata_features)
            legacy_features.append(pigment_id)
            base = np.asarray(legacy_features, dtype=np.float32)
        else:
            if self.pigment_component_names:
                pigment_features = self._formula_composition_features(code)
            else:
                pigment_features = np.zeros(len(self.pigment_base_ids), dtype=np.float32)
                try:
                    pigment_features[self._pigment_base_to_index[pigment_id]] = 1.0
                except KeyError as exc:
                    raise KeyError(f"Pigment base C{pigment_id} is missing from pigment_base_ids") from exc
            continuous_features = []
            if self.use_lab_features:
                continuous_features.extend([lab[0], lab[1], lab[2]])
            continuous_features.extend(metadata_features)
            continuous = np.asarray(continuous_features, dtype=np.float32)
            base = np.concatenate([continuous, pigment_features], axis=0)
        if not self.use_spectrum:
            return base
        spectrum = np.asarray(
            spectrum_override if spectrum_override is not None else self.spectrum_by_code[code], dtype=np.float32
        )
        return np.concatenate([base, self.transform_spectrum_features(spectrum)], axis=0)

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
            **(
                {"pigment_component_names": self.pigment_component_names}
                if self.pigment_component_names
                else {}
            ),
            "use_legacy_pigment_id": self.use_legacy_pigment_id,
            "use_spectrum": self.use_spectrum,
            "use_lab_features": self.use_lab_features,
            "drop_input_features": self.drop_input_features,
            "spectrum_feature_mode": self.spectrum_feature_mode,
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
            pigment_base_ids=(
                None
                if payload.get("pigment_component_names")
                else [int(v) for v in payload.get("pigment_base_ids", [])] or None
            ),
            pigment_component_names=[str(v) for v in payload.get("pigment_component_names", [])] or None,
            use_legacy_pigment_id=bool(use_legacy_pigment_id),
            use_spectrum=bool(use_spectrum),
            use_lab_features=bool(payload.get("use_lab_features", True)),
            drop_input_features=list(payload.get("drop_input_features", [])),
            spectrum_feature_mode=str(payload.get("spectrum_feature_mode", _infer_spectrum_feature_mode(feature_names))),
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

    def _derive_pigment_component_names(self) -> list[str]:
        """Order base ingredients by C number, then append ingredients first seen in blends."""
        components: list[str] = []
        sortable_codes: list[tuple[int, float, str]] = []
        for code in self.metadata_by_code:
            try:
                base_id, kind_id = parse_code(code)
            except ValueError:
                continue
            sortable_codes.append((base_id, kind_id, code))

        for _, _, code in sorted(sortable_codes):
            formula = self.metadata_by_code[code].get("颜料配方")
            for name in parse_pigment_formula(formula):
                if name not in components:
                    components.append(name)
        if not components:
            raise ValueError("No pigment components could be derived from 颜料配方")

        # Keep the user-defined composite basis at the end: 胭脂, then 花青.
        composite_tail = [name for name in ("胭脂", "花青") if name in components]
        components = [name for name in components if name not in composite_tail] + composite_tail
        return components

    def _formula_composition_features(self, code: str) -> np.ndarray:
        composition = parse_pigment_formula(self.metadata_by_code[code].get("颜料配方"))
        features = np.zeros(len(self.pigment_component_names), dtype=np.float32)
        for name, weight in composition.items():
            try:
                features[self._pigment_component_to_index[name]] = weight
            except KeyError as exc:
                raise KeyError(
                    f"Pigment component {name!r} for {code!r} is missing from pigment_component_names"
                ) from exc
        return features


def _infer_spectrum_feature_mode(feature_names: list[Any]) -> str:
    names = [str(name) for name in feature_names]
    has_reflectance = any(name.startswith("reflectance_") for name in names)
    has_km = any(name.startswith("km_") for name in names)
    if has_reflectance and has_km:
        return "reflectance-km"
    if has_km:
        return "km"
    return "reflectance"


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
