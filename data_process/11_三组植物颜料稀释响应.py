# -*- coding: utf-8 -*-
"""Empirical quasi-continuous dilution trajectories for C8-C10 colorants.

C8-C10 are the only groups interpreted here as same-pigment dilution responses.
C1-C7 particle-size gradients and C11-C12 formulation gradients are excluded.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import colour
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from paper_figure_layout import (
    add_axes_legend,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ANALYSIS_DIR = ROOT / "data_analysis"
IMAGE_DIR = ROOT / "data_image"
DESIGN_DIR = ROOT / "data_design"

FULL_MEASURED_LAB_CSV = DATA_DIR / "Lab训练总表.csv"
OUTPUT_RESPONSE_CSV = ANALYSIS_DIR / "analysis_plant_dilution_response_raw_metrics.csv"
OUTPUT_NORMALIZED_CSV = ANALYSIS_DIR / "analysis_plant_dilution_response_normalized_metrics.csv"
OUTPUT_RESIDUAL_CSV = ANALYSIS_DIR / "analysis_plant_same_pigment_interpolation_residuals.csv"
OUTPUT_RAW_SVG = DESIGN_DIR / "analysis_plant_dilution_response_raw.svg"
OUTPUT_RAW_PDF = IMAGE_DIR / "analysis_plant_dilution_response_raw.pdf"
OUTPUT_NORMALIZED_SVG = DESIGN_DIR / "analysis_plant_dilution_response_normalized.svg"
OUTPUT_NORMALIZED_PDF = IMAGE_DIR / "analysis_plant_dilution_response_normalized.pdf"

BASE_DILUTIONS = {
    group: {1: 0.0833333333333333, 2: 0.0612, 3: 0.04, 4: 0.0196}
    for group in ("C8", "C9", "C10")
}
PIGMENT_NAMES = {"C8": "Madder", "C9": "Indigo", "C10": "Carbon Black Ink"}
PANEL_TITLES = {
    "C8": "(a) C8 Madder",
    "C9": "(b) C9 Indigo",
    "C10": "(c) C10 Carbon Black Ink",
}
METRIC_STYLES = {
    "L": {"label": "L*", "color": "#D19A24", "marker": "o"},
    "Chroma": {"label": r"$C^*_{ab}$", "color": "#27866B", "marker": "s"},
}
ID_COLUMN_CANDIDATES = (
    "Sample_ID", "SampleID", "sample_id", "ID", "编号", "样本编号",
    "Formula", "Pigment_formula", "Label",
)
LAB_COLUMN_CANDIDATES = {
    "L": ("L", "L*", "L_star", "Lab_L"),
    "a": ("a", "a*", "a_star", "Lab_a"),
    "b": ("b", "b*", "b_star", "Lab_b"),
}
CHROMA_CANDIDATES = ("Chroma", "C*", "C*ab", "C_star", "C_ab")
DELTA_E00_CANDIDATES = (
    "Delta_E00_from_initial", "DeltaE00_from_initial", "DE00_from_initial",
)
DELTA_E00_FROM_INITIAL = "ΔE₀₀_from_initial"
DELTA_E00_RESIDUAL = "ΔE₀₀_residual"


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    folded = {str(column).casefold(): column for column in df.columns}
    for candidate in candidates:
        if candidate.casefold() in folded:
            return folded[candidate.casefold()]
    return None


def parse_sample_id(sample_id: object) -> dict[str, object] | None:
    """Parse prepared or two-part IDs separated by +, underscore, or slash."""
    if pd.isna(sample_id):
        return None
    compact = str(sample_id).strip().upper()
    parts = [part.strip() for part in re.split(r"\s*(?:\+|_|/)\s*", compact)]
    if len(parts) not in (1, 2) or any(not part for part in parts):
        return None
    components: list[tuple[str, int]] = []
    for part in parts:
        match = re.fullmatch(r"(C(?:[1-9]|1[0-2]))-([1-4])", part)
        if match is None:
            return None
        components.append((match.group(1), int(match.group(2))))
    components.sort(key=lambda item: (int(item[0][1:]), item[1]))
    return {
        "groups": tuple(group for group, _ in components),
        "levels": tuple(level for _, level in components),
        "components": tuple(f"{group}-{level}" for group, level in components),
    }


def classify_sample_type(parsed: dict[str, object] | None) -> str | None:
    if parsed is None:
        return None
    return "prepared" if len(parsed["components"]) == 1 else "same-pigment mixture"


def is_valid_dilution_response_sample(parsed: dict[str, object] | None) -> bool:
    """Keep C8-C10 prepared samples and six distinct-level within-group pairs."""
    sample_type = classify_sample_type(parsed)
    if parsed is None or sample_type is None:
        return False
    groups = tuple(str(group) for group in parsed["groups"])
    levels = tuple(int(level) for level in parsed["levels"])
    if groups[0] not in BASE_DILUTIONS:
        return False
    if sample_type == "prepared":
        return True
    # Self-pairs reproduce an endpoint rather than add an interpolated dilution state.
    return len(set(groups)) == 1 and levels[0] != levels[1]


def compute_effective_dilution(parsed: dict[str, object]) -> float:
    group = str(parsed["groups"][0])
    values = [BASE_DILUTIONS[group][int(level)] for level in parsed["levels"]]
    return float(np.mean(values))


def compute_chroma_if_missing(
    source: pd.DataFrame, a_column: str, b_column: str,
) -> pd.Series:
    chroma_column = _find_column(source, CHROMA_CANDIDATES)
    if chroma_column is not None:
        return pd.to_numeric(source[chroma_column], errors="raise")
    warnings.warn("Chroma not found; computing chroma = sqrt(a^2 + b^2).")
    a_values = pd.to_numeric(source[a_column], errors="raise")
    b_values = pd.to_numeric(source[b_column], errors="raise")
    return np.hypot(a_values, b_values)


def compute_delta_e00_from_initial(
    data: pd.DataFrame, source_delta_column: str | None,
) -> tuple[pd.DataFrame, str, str]:
    """Compute ΔE₀₀ from each group's highest-concentration prepared sample."""
    result = data.copy()
    source_values = None
    if source_delta_column is not None and "_source_delta" in result.columns:
        source_values = result.pop("_source_delta").astype(float)

    result[DELTA_E00_FROM_INITIAL] = np.nan
    for group in BASE_DILUTIONS:
        initial = result.loc[result["Sample_ID"] == f"{group}-1", ["L", "a", "b"]]
        if len(initial) != 1:
            raise ValueError(f"Expected exactly one initial sample: {group}-1")
        initial_lab = initial.iloc[0].to_numpy(float)
        mask = result["Group"] == group
        labs = result.loc[mask, ["L", "a", "b"]].to_numpy(float)
        baseline = np.repeat(initial_lab[None, :], len(labs), axis=0)
        result.loc[mask, DELTA_E00_FROM_INITIAL] = np.asarray(
            colour.delta_E(labs, baseline, method="CIE 2000"),
            dtype=float,
        )
    if source_values is not None and not np.allclose(
        result[DELTA_E00_FROM_INITIAL].to_numpy(float),
        source_values.to_numpy(float),
        atol=1e-6,
    ):
        warnings.warn(
            f"{source_delta_column} differs from recomputed CIEDE2000 values; "
            f"using recomputed {DELTA_E00_FROM_INITIAL}."
        )
    return result, DELTA_E00_FROM_INITIAL, "ΔE₀₀ from initial"


def load_quasi_continuous_dilution_data(path: Path) -> tuple[pd.DataFrame, str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Full measured Lab table not found: {path}")
    source = pd.read_csv(path, encoding="utf-8-sig")
    id_column = _find_column(source, ID_COLUMN_CANDIDATES)
    lab_columns = {
        target: _find_column(source, candidates)
        for target, candidates in LAB_COLUMN_CANDIDATES.items()
    }
    missing = []
    if id_column is None:
        missing.append("sample ID (tried: " + ", ".join(ID_COLUMN_CANDIDATES) + ")")
    missing.extend(name for name, column in lab_columns.items() if column is None)
    if missing:
        raise ValueError("Missing required input columns: " + "; ".join(missing))

    assert id_column is not None
    assert all(column is not None for column in lab_columns.values())
    l_column, a_column, b_column = (
        str(lab_columns["L"]), str(lab_columns["a"]), str(lab_columns["b"])
    )
    source_chroma = compute_chroma_if_missing(source, a_column, b_column)
    delta_column = _find_column(source, DELTA_E00_CANDIDATES)

    rows: list[dict[str, object]] = []
    for index, source_row in source.iterrows():
        parsed = parse_sample_id(source_row[id_column])
        if not is_valid_dilution_response_sample(parsed):
            continue
        assert parsed is not None
        components = tuple(str(component) for component in parsed["components"])
        group = str(parsed["groups"][0])
        effective = compute_effective_dilution(parsed)
        row = {
            "Sample_ID": "+".join(components),
            "Group": group,
            "Pigment_name": PIGMENT_NAMES[group],
            "Sample_type": classify_sample_type(parsed),
            "Component_1": components[0],
            "Component_2": components[1] if len(components) == 2 else "",
            "Effective_dilution": effective,
            "Effective_dilution_pct": effective * 100.0,
            "L": float(source_row[l_column]),
            "a": float(source_row[a_column]),
            "b": float(source_row[b_column]),
            "Chroma": float(source_chroma.loc[index]),
        }
        if delta_column is not None:
            row["_source_delta"] = float(source_row[delta_column])
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No valid C8-C10 dilution-response samples were found.")
    duplicates = result.loc[result.duplicated("Sample_ID", keep=False), "Sample_ID"].unique()
    if len(duplicates):
        raise ValueError(f"Duplicate canonical sample IDs: {duplicates.tolist()}")
    result, delta_metric, delta_label = compute_delta_e00_from_initial(
        result, delta_column
    )

    for group in BASE_DILUTIONS:
        counts = result.loc[result["Group"] == group, "Sample_type"].value_counts()
        if int(counts.get("prepared", 0)) != 4 or int(counts.get("same-pigment mixture", 0)) != 6:
            raise ValueError(
                f"{group}: expected prepared n=4 and mixture n=6; found "
                f"prepared n={int(counts.get('prepared', 0))}, "
                f"mixture n={int(counts.get('same-pigment mixture', 0))}."
            )
    result = result.sort_values(
        ["Group", "Effective_dilution_pct", "Sample_type"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return result, delta_metric, delta_label


def is_direct_prepared_plant_dilution_sample(
    parsed: dict[str, object] | None,
) -> bool:
    """Accept only the 12 directly prepared C8-C10 dilution samples."""
    return (
        parsed is not None
        and classify_sample_type(parsed) == "prepared"
        and str(parsed["groups"][0]) in BASE_DILUTIONS
    )


def assign_pigment_fraction(group: str, gradient: int) -> float:
    try:
        return float(BASE_DILUTIONS[group][gradient])
    except KeyError as exc:
        raise ValueError(f"Unsupported direct dilution level: {group}-{gradient}") from exc


def load_direct_dilution_response_data(
    path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Return the 12 main-figure rows plus the full set used for residuals."""
    full_data, delta_metric, delta_label = load_quasi_continuous_dilution_data(path)
    direct = full_data[full_data["Sample_type"] == "prepared"].copy()
    direct["Gradient"] = direct["Sample_ID"].str.extract(r"-([1-4])$")[0].astype(int)
    direct["Pigment_fraction"] = [
        assign_pigment_fraction(group, gradient)
        for group, gradient in zip(direct["Group"], direct["Gradient"])
    ]
    direct["Pigment_fraction_pct"] = direct["Pigment_fraction"] * 100.0
    direct = direct.sort_values(
        ["Group", "Pigment_fraction_pct"], ascending=[True, False]
    ).reset_index(drop=True)
    if len(direct) != 12:
        raise ValueError(f"Expected 12 directly prepared C8-C10 samples, found {len(direct)}.")
    columns = [
        "Sample_ID", "Group", "Pigment_name", "Gradient",
        "Pigment_fraction", "Pigment_fraction_pct", "L", "a", "b",
        "Chroma", delta_metric,
    ]
    return direct[columns], full_data, delta_metric, delta_label


def normalize_direct_metrics(
    data: pd.DataFrame, metrics: tuple[str, ...],
) -> pd.DataFrame:
    """Add group-wise 0-1 columns while preserving all raw measurements."""
    result = data.copy()
    for group in ("C8", "C9", "C10"):
        mask = result["Group"] == group
        for metric in metrics:
            values = result.loc[mask, metric].astype(float)
            span = float(values.max() - values.min())
            result.loc[mask, f"{metric}_normalized"] = (
                (values - float(values.min())) / span if span > 1e-12 else 0.0
            )
    return result


def draw_pigment_panel(
    ax,
    data: pd.DataFrame,
    group: str,
    metric_styles: dict[str, dict[str, str]],
    *,
    normalized: bool,
) -> None:
    """Overlay raw or normalized L*, chroma, and CIEDE2000 responses."""
    part = data[data["Group"] == group].sort_values(
        "Pigment_fraction_pct", ascending=False
    )
    for metric, style in metric_styles.items():
        value_column = f"{metric}_normalized" if normalized else metric
        ax.plot(
            part["Pigment_fraction_pct"], part[value_column],
            color=style["color"], marker=style["marker"],
            markerfacecolor=style["color"], markeredgecolor=style["color"],
            linewidth=1.7, markersize=4.8, alpha=0.92, zorder=3,
        )
    ax.set_title(PANEL_TITLES[group], pad=9)
    ax.set_xlabel("Pigment fraction (%)")
    ax.set_ylabel("Normalized response" if normalized else "Raw colourimetric value")
    if normalized:
        ax.set_ylim(-0.06, 1.08)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ticks = [8.33, 6.12, 4.00, 1.96]
    ax.set_xticks(ticks, [f"{value:.2f}" for value in ticks])
    x_span = ticks[0] - ticks[-1]
    ax.set_xlim(ticks[0] + 0.07 * x_span, ticks[-1] - 0.07 * x_span)
    ax.grid(True, linestyle=":", linewidth=0.65, alpha=0.20)


def add_panel_legend(
    ax,
    metric_styles: dict[str, dict[str, str]],
    *,
    loc: str = "best",
    bbox_to_anchor=None,
) -> None:
    handles = [
        Line2D(
            [0], [0], color=style["color"], linewidth=1.7,
            marker=style["marker"], markerfacecolor=style["color"],
            markersize=4.8, label=style["label"],
        )
        for style in metric_styles.values()
    ]
    kwargs = {"loc": loc}
    if bbox_to_anchor is not None:
        kwargs["bbox_to_anchor"] = bbox_to_anchor
    add_axes_legend(ax, handles=handles, ncol=1, **kwargs)


def compute_interpolation_residuals(data: pd.DataFrame) -> pd.DataFrame:
    """Retain CIEDE2000 interpolation residuals for later statistical analysis."""
    prepared = data[data["Sample_type"] == "prepared"].set_index("Sample_ID")
    records: list[dict[str, object]] = []
    for _, row in data[data["Sample_type"] == "same-pigment mixture"].iterrows():
        component_1, component_2 = str(row["Component_1"]), str(row["Component_2"])
        predicted = (
            prepared.loc[component_1, ["L", "a", "b"]].to_numpy(float)
            + prepared.loc[component_2, ["L", "a", "b"]].to_numpy(float)
        ) / 2.0
        observed = row[["L", "a", "b"]].to_numpy(float)
        records.append({
            "Sample_ID": row["Sample_ID"], "Group": row["Group"],
            "Pigment_name": row["Pigment_name"],
            "Component_1": component_1, "Component_2": component_2,
            "Effective_dilution_pct": row["Effective_dilution_pct"],
            "L_observed": observed[0], "a_observed": observed[1], "b_observed": observed[2],
            "L_pred": predicted[0], "a_pred": predicted[1], "b_pred": predicted[2],
            DELTA_E00_RESIDUAL: float(colour.delta_E(predicted, observed, method="CIE 2000")),
        })
    return pd.DataFrame(records).sort_values(
        ["Group", "Effective_dilution_pct"], ascending=[True, False]
    ).reset_index(drop=True)


def render_response_figure(
    data: pd.DataFrame,
    metric_styles: dict[str, dict[str, str]],
    *,
    normalized: bool,
    svg_path: Path,
    pdf_path: Path,
) -> None:
    """Render one three-panel response variant with identical paper geometry."""
    fig, axes = make_full_width_three_panel_figure()
    for ax, group in zip(axes, ("C8", "C9", "C10")):
        draw_pigment_panel(
            ax, data, group, metric_styles, normalized=normalized,
        )
        if not normalized and group == "C8":
            add_panel_legend(
                ax, metric_styles, loc="center right", bbox_to_anchor=(0.99, 0.68),
            )
        else:
            add_panel_legend(ax, metric_styles, loc="best")
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, svg_path, pdf_path)
    plt.close(fig)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    data, full_data, delta_metric, delta_label = load_direct_dilution_response_data(
        FULL_MEASURED_LAB_CSV
    )
    data.to_csv(OUTPUT_RESPONSE_CSV, index=False, encoding="utf-8-sig")
    compute_interpolation_residuals(full_data).to_csv(
        OUTPUT_RESIDUAL_CSV, index=False, encoding="utf-8-sig"
    )

    metric_styles = dict(METRIC_STYLES)
    metric_styles[delta_metric] = {
        "label": r"$\Delta E_{00}$",
        "color": "#B8403A",
        "marker": "D",
    }
    normalized_data = normalize_direct_metrics(
        data, ("L", "Chroma", delta_metric)
    )
    normalized_data.to_csv(
        OUTPUT_NORMALIZED_CSV, index=False, encoding="utf-8-sig"
    )
    render_response_figure(
        data, metric_styles, normalized=False,
        svg_path=OUTPUT_RAW_SVG, pdf_path=OUTPUT_RAW_PDF,
    )
    render_response_figure(
        normalized_data, metric_styles, normalized=True,
        svg_path=OUTPUT_NORMALIZED_SVG, pdf_path=OUTPUT_NORMALIZED_PDF,
    )

    print(f"Saved: {OUTPUT_RESPONSE_CSV}")
    print(f"Saved: {OUTPUT_NORMALIZED_CSV}")
    print(f"Saved: {OUTPUT_RESIDUAL_CSV}")
    print(f"Saved: {OUTPUT_RAW_SVG}")
    print(f"Saved: {OUTPUT_RAW_PDF}")
    print(f"Saved: {OUTPUT_NORMALIZED_SVG}")
    print(f"Saved: {OUTPUT_NORMALIZED_PDF}")
    print("Colour-difference metric: Delta E00")
    for group in ("C8", "C9", "C10"):
        print(f"{group} prepared n={int((data['Group'] == group).sum())}")


if __name__ == "__main__":
    main()
