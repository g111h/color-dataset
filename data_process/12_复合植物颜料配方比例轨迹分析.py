# -*- coding: utf-8 -*-
"""Composite organic-colorant formula-ratio trajectory analysis for C11 and C12.

输出：
  · data_design/analysis_compound_plant_formula_trajectory.svg
  · data_image/analysis_compound_plant_formula_trajectory.pdf
  · data_analysis/analysis_compound_plant_formula_trajectory_points.csv
  · data_analysis/analysis_compound_plant_formula_trajectory_summary.csv
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from paper_figure_layout import (
    apply_axis_typography,
    apply_fixed_y_label_position,
    make_full_width_three_panel_figure,
    place_legend_avoiding_content,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

# -----------------------------------------------------------------------------
# User-editable parameters
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"
INPUT_PATH = DATA_DIR / "Lab训练总表.csv"

DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)
COLUMN_MAP = {
    "sample_id": "Label",  # Change to "sample_id" for a generic input table.
    "L": "L",
    "a": "a",
    "b": "b",
}
JITTER_WIDTH = 0.8
DELTA_EAB_COLUMN = "ΔE*ab"
DELTA_E00_COLUMN = "ΔE₀₀"
USE_DELTA_E = DELTA_E00_COLUMN  # Retained as a configurable plotting metric.

OUTPUT_STEM = "analysis_compound_plant_formula_trajectory"
OUTPUT_POINTS_CSV = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_points.csv"
OUTPUT_SUMMARY_CSV = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_summary.csv"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
PREPARED_RATIOS = {1: 20.0, 2: 40.0, 3: 60.0, 4: 80.0}
PIGMENT_INFO = {
    "C11": {"name": "Wisteria Purple", "component": "carmine_fraction", "color": "#8D5AA6", "marker": "o"},
    "C12": {"name": "Grass Green", "component": "gamboge_fraction", "color": "#609B4F", "marker": "s"},
}
SAMPLE_PATTERN = re.compile(r"^(C11|C12)-([1-4])$", re.IGNORECASE)
BASELINE_COLOR = "#555555"
BASELINE_STYLE = "--"
BASELINE_LINEWIDTH = 1.2
BASELINE_ALPHA = 0.78

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})


def build_shared_legend_handles() -> list[Line2D]:
    pigment_handles = [
        Line2D(
            [0], [0], color=style["color"], linewidth=1.8,
            label=style["name"],
        )
        for style in PIGMENT_INFO.values()
    ]
    baseline_handle = Line2D(
        [0], [0], color=BASELINE_COLOR, linestyle=BASELINE_STYLE,
        linewidth=BASELINE_LINEWIDTH, label="Linear baseline",
    )
    sample_handles = [
        Line2D(
            [0], [0], color="#333333", marker="o", linestyle="none",
            markerfacecolor="#333333", markeredgecolor="#333333",
            markersize=5, label="Prepared",
        ),
        Line2D(
            [0], [0], color="#333333", marker="o", linestyle="none",
            markerfacecolor="white", markeredgecolor="#333333",
            markeredgewidth=1.2, markersize=5, label="Secondary",
        ),
    ]
    return [*pigment_handles, baseline_handle, *sample_handles]


def add_inset_shared_legend(ax: plt.Axes) -> None:
    handles = build_shared_legend_handles()
    place_legend_avoiding_content(
        ax,
        handles=handles,
        labels=[handle.get_label() for handle in handles],
        locs=("upper right", "lower right", "center right", "upper left", "lower left", "center left"),
        ncol=1,
    )


def load_data(input_path: str | Path) -> pd.DataFrame:
    """Read CSV or Excel input using common Chinese-compatible encodings."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise RuntimeError(f"Unable to decode CSV: {path}") from last_error
    raise ValueError(f"Unsupported input format: {suffix}; use CSV, XLS, or XLSX.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename configured source columns to sample_id/L/a/b and validate them."""
    required_targets = ("sample_id", "L", "a", "b")
    missing_map = [target for target in required_targets if target not in COLUMN_MAP]
    if missing_map:
        raise ValueError(f"COLUMN_MAP is missing keys: {missing_map}")
    missing_sources = [COLUMN_MAP[target] for target in required_targets if COLUMN_MAP[target] not in df.columns]
    if missing_sources:
        raise ValueError(
            f"Input is missing mapped columns: {missing_sources}. "
            f"Available columns include: {list(df.columns[:20])}"
        )
    rename_map = {COLUMN_MAP[target]: target for target in required_targets}
    result = df.rename(columns=rename_map).copy()
    result["sample_id"] = result["sample_id"].astype(str).str.replace(r"\s+", "", regex=True)
    for column in ("L", "a", "b"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    invalid = result[["L", "a", "b"]].isna().any(axis=1)
    if invalid.any():
        examples = result.loc[invalid, "sample_id"].head(5).tolist()
        raise ValueError(f"Non-numeric or missing Lab values for samples: {examples}")
    return result


def parse_sample_id(sample_id: Any) -> dict[str, Any] | None:
    """Parse valid C11/C12 prepared or distinct-parent within-group mixtures."""
    compact = re.sub(r"\s+", "", str(sample_id).upper())
    parts = compact.split("+")
    if len(parts) not in (1, 2):
        return None
    parsed: list[tuple[str, int]] = []
    for part in parts:
        match = SAMPLE_PATTERN.fullmatch(part)
        if match is None:
            return None
        parsed.append((match.group(1).upper(), int(match.group(2))))
    groups = {group for group, _ in parsed}
    if len(groups) != 1:
        return None
    if len(parsed) == 2 and parsed[0][1] == parsed[1][1]:
        # Self mixtures duplicate a prepared endpoint and are not path replicates.
        return None
    parsed.sort(key=lambda item: item[1])
    group = parsed[0][0]
    levels = tuple(level for _, level in parsed)
    return {
        "pigment_group": group,
        "pigment_name": PIGMENT_INFO[group]["name"],
        "sample_type": "prepared" if len(levels) == 1 else "secondary",
        "levels": levels,
        "components": tuple(f"{group}-{level}" for level in levels),
    }


def compute_effective_ratio(sample_id: str) -> float:
    parsed = parse_sample_id(sample_id)
    if parsed is None:
        raise ValueError(f"Invalid composite-organic-colorant sample ID: {sample_id}")
    ratios = [PREPARED_RATIOS[level] for level in parsed["levels"]]
    return float(np.mean(ratios))


def classify_pathway(sample_id: str) -> str:
    parsed = parse_sample_id(sample_id)
    if parsed is None:
        raise ValueError(f"Invalid composite-organic-colorant sample ID: {sample_id}")
    if parsed["sample_type"] == "prepared":
        return "direct"
    levels = set(parsed["levels"])
    if levels == {1, 4}:
        return "endpoint-pair"
    if levels == {2, 3}:
        return "middle-pair"
    if abs(parsed["levels"][0] - parsed["levels"][1]) == 1:
        return "adjacent-pair"
    return "secondary-pair"


def compute_linear_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Add endpoint-linear interpolated Lab values independently for C11/C12."""
    result = df.copy()
    for group in PIGMENT_INFO:
        group_mask = result["pigment_group"] == group
        group_data = result[group_mask]
        endpoint_labs: dict[float, np.ndarray] = {}
        for ratio, suffix in ((20.0, "1"), (80.0, "4")):
            sample_id = f"{group}-{suffix}"
            endpoint = group_data[
                (group_data["sample_id"] == sample_id)
                & (group_data["sample_type"] == "prepared")
            ]
            if len(endpoint) != 1:
                raise ValueError(
                    f"Required endpoint {sample_id} is missing or duplicated; found {len(endpoint)} row(s)."
                )
            endpoint_labs[ratio] = endpoint.iloc[0][["L", "a", "b"]].to_numpy(float)
        lab20, lab80 = endpoint_labs[20.0], endpoint_labs[80.0]
        ratios = result.loc[group_mask, "effective_ratio"].to_numpy(float)
        t = ((ratios - 20.0) / 60.0)[:, None]
        interpolated = lab20 + t * (lab80 - lab20)
        result.loc[group_mask, ["L_interp", "a_interp", "b_interp"]] = interpolated
    return result


def ciede2000(lab1: np.ndarray | list[float], lab2: np.ndarray | list[float]) -> float:
    """Pure-Python scalar implementation of the CIEDE2000 colour difference."""
    L1, a1, b1 = map(float, lab1)
    L2, a2, b2 = map(float, lab2)
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = (C1 + C2) / 2.0
    C7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C7 / (C7 + 25.0 ** 7))) if C_bar else 0.5
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    def hue_degrees(a_value: float, b_value: float) -> float:
        if a_value == 0.0 and b_value == 0.0:
            return 0.0
        return math.degrees(math.atan2(b_value, a_value)) % 360.0

    h1p = hue_degrees(a1p, b1)
    h2p = hue_degrees(a2p, b2)
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if dh > 180.0:
            dh -= 360.0
        elif dh < -180.0:
            dh += 360.0
        dhp = dh
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))
    L_bar = (L1 + L2) / 2.0
    C_bar_p = (C1p + C2p) / 2.0
    if C1p * C2p == 0.0:
        h_bar = h1p + h2p
    else:
        difference = abs(h1p - h2p)
        if difference <= 180.0:
            h_bar = (h1p + h2p) / 2.0
        elif h1p + h2p < 360.0:
            h_bar = (h1p + h2p + 360.0) / 2.0
        else:
            h_bar = (h1p + h2p - 360.0) / 2.0
    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar))
        + 0.32 * math.cos(math.radians(3.0 * h_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar - 63.0))
    )
    dtheta = 30.0 * math.exp(-((h_bar - 275.0) / 25.0) ** 2)
    Rc = 2.0 * math.sqrt(C_bar_p ** 7 / (C_bar_p ** 7 + 25.0 ** 7)) if C_bar_p else 0.0
    Sl = 1.0 + 0.015 * (L_bar - 50.0) ** 2 / math.sqrt(20.0 + (L_bar - 50.0) ** 2)
    Sc = 1.0 + 0.045 * C_bar_p
    Sh = 1.0 + 0.015 * C_bar_p * T
    Rt = -math.sin(math.radians(2.0 * dtheta)) * Rc
    term_L = dLp / Sl
    term_C = dCp / Sc
    term_H = dHp / Sh
    return math.sqrt(term_L ** 2 + term_C ** 2 + term_H ** 2 + Rt * term_C * term_H)


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    measured = result[["L", "a", "b"]].to_numpy(float)
    interpolated = result[["L_interp", "a_interp", "b_interp"]].to_numpy(float)
    result[DELTA_EAB_COLUMN] = np.linalg.norm(measured - interpolated, axis=1)
    result[DELTA_E00_COLUMN] = [ciede2000(lab, baseline) for lab, baseline in zip(measured, interpolated)]
    result["hue_angle"] = np.degrees(np.arctan2(result["b"], result["a"])) % 360.0
    return result


def _jittered_x(part: pd.DataFrame) -> np.ndarray:
    """Deterministically separate secondary path replicates at equal ratios."""
    x = part["effective_ratio"].to_numpy(float).copy()
    for ratio in sorted(part["effective_ratio"].unique()):
        indices = np.flatnonzero(
            (part["effective_ratio"].to_numpy(float) == ratio)
            & (part["sample_type"].to_numpy(str) == "secondary")
        )
        if len(indices) > 1:
            x[indices] += np.linspace(-JITTER_WIDTH, JITTER_WIDTH, len(indices))
    return x


def _unwrap_prepared_hue(prepared: pd.DataFrame) -> np.ndarray:
    radians = np.deg2rad(prepared["hue_angle"].to_numpy(float))
    return np.rad2deg(np.unwrap(radians))


def _align_hue_to_prepared_branch(part: pd.DataFrame, prepared: pd.DataFrame) -> np.ndarray:
    """Map secondary angles onto the nearest branch of the unwrapped prepared trend."""
    prepared_x = prepared["effective_ratio"].to_numpy(float)
    prepared_hue = _unwrap_prepared_hue(prepared)
    reference = np.interp(part["effective_ratio"].to_numpy(float), prepared_x, prepared_hue)
    raw = part["hue_angle"].to_numpy(float)
    candidates = np.column_stack([raw - 360.0, raw, raw + 360.0])
    nearest = np.argmin(np.abs(candidates - reference[:, None]), axis=1)
    return candidates[np.arange(len(part)), nearest]


def _plot_group_points(ax, part: pd.DataFrame, y_column: str, hue_panel: bool = False) -> None:
    group = str(part["pigment_group"].iloc[0])
    style = PIGMENT_INFO[group]
    prepared = part[part["sample_type"] == "prepared"].sort_values("effective_ratio")
    secondary = part[part["sample_type"] == "secondary"].sort_values(
        ["effective_ratio", "sample_id"]
    )
    prepared_y = _unwrap_prepared_hue(prepared) if hue_panel else prepared[y_column].to_numpy(float)
    ax.plot(
        prepared["effective_ratio"], prepared_y,
        color=style["color"], marker=style["marker"], linewidth=1.65,
        markersize=5.2, markerfacecolor=style["color"], markeredgecolor=style["color"],
        zorder=3,
    )
    if len(secondary):
        secondary_y = (
            _align_hue_to_prepared_branch(secondary, prepared)
            if hue_panel else secondary[y_column].to_numpy(float)
        )
        ax.scatter(
            _jittered_x(secondary), secondary_y,
            marker=style["marker"], s=35, facecolors="white",
            edgecolors=style["color"], linewidths=1.2, zorder=4,
        )


def _plot_hue_linear_baseline(ax: plt.Axes, prepared: pd.DataFrame) -> None:
    ratios = prepared["effective_ratio"].to_numpy(float)
    prepared_hue = _unwrap_prepared_hue(prepared)
    ax.plot(
        [ratios[0], ratios[-1]], [prepared_hue[0], prepared_hue[-1]],
        color=BASELINE_COLOR, linestyle=BASELINE_STYLE,
        linewidth=BASELINE_LINEWIDTH, alpha=BASELINE_ALPHA, zorder=1,
    )


def plot_compound_trajectory(df: pd.DataFrame) -> None:
    fig, axes = make_full_width_three_panel_figure()
    ax_ab, ax_de, ax_hue = axes

    # Panel a: measured prepared path, endpoint-linear baseline, and secondary points.
    for group, style in PIGMENT_INFO.items():
        part = df[df["pigment_group"] == group]
        prepared = part[part["sample_type"] == "prepared"].sort_values("effective_ratio")
        secondary = part[part["sample_type"] == "secondary"].sort_values(
            ["effective_ratio", "sample_id"]
        )
        ax_ab.plot(
            prepared["a"], prepared["b"], color=style["color"], linewidth=1.8,
            marker=style["marker"], markersize=5.5,
            markerfacecolor=style["color"], markeredgecolor=style["color"], zorder=3,
        )
        endpoints = prepared[prepared["effective_ratio"].isin([20.0, 80.0])].sort_values("effective_ratio")
        ax_ab.plot(
            endpoints["a"], endpoints["b"], color=BASELINE_COLOR,
            linestyle=BASELINE_STYLE, linewidth=BASELINE_LINEWIDTH,
            alpha=BASELINE_ALPHA, zorder=1,
        )
        ax_ab.scatter(
            secondary["a"], secondary["b"], marker=style["marker"], s=38,
            facecolors="white", edgecolors=style["color"], linewidths=1.2, zorder=4,
        )
        start = prepared.iloc[0]
        end = prepared.iloc[-1]
        ax_ab.annotate(
            "", xy=(end["a"], end["b"]), xytext=(start["a"], start["b"]),
            arrowprops={"arrowstyle": "->", "color": style["color"], "lw": 1.1,
                        "shrinkA": 6, "shrinkB": 6, "alpha": 0.85},
            zorder=2,
        )

    ax_ab.set_xlabel("CIE a*")
    ax_ab.set_ylabel("CIE b*")
    ax_ab.set_aspect("equal", adjustable="datalim")
    ax_ab.set_title("(a) CIE a*b* trajectory")

    # Panels b/c share the same group/sample encoding.
    ax_de.axhline(
        0, color=BASELINE_COLOR, linestyle=BASELINE_STYLE,
        linewidth=BASELINE_LINEWIDTH, alpha=BASELINE_ALPHA, zorder=1,
    )
    for group in PIGMENT_INFO:
        part = df[df["pigment_group"] == group].sort_values(
            ["effective_ratio", "sample_type", "sample_id"]
        )
        prepared = part[part["sample_type"] == "prepared"].sort_values("effective_ratio")
        _plot_hue_linear_baseline(ax_hue, prepared)
        _plot_group_points(ax_de, part, USE_DELTA_E, hue_panel=False)
        _plot_group_points(ax_hue, part, "hue_angle", hue_panel=True)
    ax_de.set_xlabel("Effective formula ratio (%)")
    ax_de.set_ylabel(r"$\Delta E_{00}$ deviation")
    ax_de.set_title("(b) Deviation from linear interpolation")
    ax_hue.set_xlabel("Effective formula ratio (%)")
    ax_hue.set_ylabel("Hue angle h°")
    ax_hue.set_title("(c) Formula ratio versus hue angle")
    for ax in (ax_de, ax_hue):
        ax.set_xlim(17, 83)
        ax.set_xticks([20, 30, 40, 50, 60, 70, 80])

    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.65, alpha=0.30)
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax, x=-0.07 if ax in (ax_de, ax_hue) else -0.10)
        thin_overlapping_ticks(fig, ax)

    add_inset_shared_legend(ax_ab)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    print(f"  已保存: {OUTPUT_SVG}")
    print(f"  已保存: {OUTPUT_PDF}")
    plt.close(fig)


def _circular_summary_degrees(values: pd.Series) -> tuple[float, float]:
    radians = np.deg2rad(values.to_numpy(float))
    mean_sin = float(np.mean(np.sin(radians)))
    mean_cos = float(np.mean(np.cos(radians)))
    mean_angle = math.degrees(math.atan2(mean_sin, mean_cos)) % 360.0
    resultant = min(1.0, max(1e-15, math.hypot(mean_sin, mean_cos)))
    circular_sd = math.degrees(math.sqrt(-2.0 * math.log(resultant)))
    return mean_angle, circular_sd


def export_tables(df: pd.DataFrame) -> None:
    point_columns = [
        "sample_id", "pigment_group", "pigment_name", "sample_type", "pathway",
        "effective_ratio", "L", "a", "b", "L_interp", "a_interp", "b_interp",
        DELTA_EAB_COLUMN, DELTA_E00_COLUMN, "hue_angle",
    ]
    df[point_columns].sort_values(
        ["pigment_group", "effective_ratio", "sample_type", "sample_id"]
    ).to_csv(
        OUTPUT_POINTS_CSV,
        index=False, encoding="utf-8-sig",
    )

    records: list[dict[str, Any]] = []
    for (group, ratio), part in df.groupby(["pigment_group", "effective_ratio"], sort=True):
        mean_hue, sd_hue = _circular_summary_degrees(part["hue_angle"])
        records.append({
            "pigment_group": group,
            "effective_ratio": ratio,
            "n": len(part),
            "mean_ΔE₀₀": part[DELTA_E00_COLUMN].mean(),
            "sd_ΔE₀₀": part[DELTA_E00_COLUMN].std(ddof=1),
            "min_ΔE₀₀": part[DELTA_E00_COLUMN].min(),
            "max_ΔE₀₀": part[DELTA_E00_COLUMN].max(),
            "mean_hue_angle": mean_hue,
            "sd_hue_angle": sd_hue,
            "pathways": "|".join(sorted(part["pathway"].unique())),
        })
    pd.DataFrame(records).to_csv(
        OUTPUT_SUMMARY_CSV,
        index=False, encoding="utf-8-sig",
    )
    print(f"  已保存: {OUTPUT_POINTS_CSV}")
    print(f"  已保存: {OUTPUT_SUMMARY_CSV}")


def main() -> None:
    raw = load_data(INPUT_PATH)
    print(f"Read rows: {len(raw)}")
    standardized = standardize_columns(raw)
    parsed_rows: list[dict[str, Any]] = []
    for _, row in standardized.iterrows():
        parsed = parse_sample_id(row["sample_id"])
        if parsed is None:
            continue
        record = row.to_dict()
        record.update({
            "pigment_group": parsed["pigment_group"],
            "pigment_name": parsed["pigment_name"],
            "sample_type": parsed["sample_type"],
            "pathway": classify_pathway(row["sample_id"]),
            "effective_ratio": compute_effective_ratio(row["sample_id"]),
        })
        parsed_rows.append(record)
    analysis = pd.DataFrame(parsed_rows)
    if analysis.empty:
        raise ValueError("No valid C11/C12 prepared or secondary samples were retained.")
    duplicate_ids = analysis.loc[analysis.duplicated("sample_id", keep=False), "sample_id"].unique()
    if len(duplicate_ids):
        raise ValueError(f"Duplicate analysis sample IDs: {duplicate_ids.tolist()}")
    print(f"Retained C11/C12 analysis rows: {len(analysis)}")
    for group in PIGMENT_INFO:
        part = analysis[analysis["pigment_group"] == group]
        prepared_n = int((part["sample_type"] == "prepared").sum())
        secondary_n = int((part["sample_type"] == "secondary").sum())
        print(f"{group}: prepared={prepared_n}, secondary={secondary_n}")
        if prepared_n != 4 or secondary_n != 6:
            raise ValueError(
                f"{group} expected prepared=4 and secondary=6; "
                f"found prepared={prepared_n}, secondary={secondary_n}."
            )
    endpoint_ids = ("C11-1", "C11-4", "C12-1", "C12-4")
    missing_endpoints = [endpoint for endpoint in endpoint_ids if endpoint not in set(analysis["sample_id"])]
    if missing_endpoints:
        raise ValueError(f"Missing required prepared endpoints: {missing_endpoints}")
    print("Endpoints found: " + ", ".join(endpoint_ids))

    analysis = compute_linear_baseline(analysis)
    analysis = compute_metrics(analysis)
    print("导出分析表:")
    export_tables(analysis)
    print("生成图表:")
    plot_compound_trajectory(analysis)
    print(f"分析表目录: {DATA_ANALYSIS_DIR}")
    print(f"图片目录: {DATA_IMAGE_DIR}")


if __name__ == "__main__":
    main()
