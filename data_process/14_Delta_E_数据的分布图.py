# -*- coding: utf-8 -*-
"""Paper figure: pairwise ΔE₀₀ distribution of distinct formulations.

Population definition
---------------------
Each unordered pair of generated formulations is retained only when its four
pigment IDs are all different.  Panel (a) shows their full distance
distribution, panel (b) shows the cumulative near-match rate at predefined
CIEDE2000 thresholds, and panel (c) magnifies the ΔE₀₀ < 2 subset.

Outputs
-------
* data_design/findings_generated_pair_delta_e_distribution.svg
* data_image/findings_generated_pair_delta_e_distribution.pdf
* data_analysis/analysis_generated_pair_delta_e_summary.csv
* data_analysis/analysis_generated_pair_delta_e_histogram.csv
* data_analysis/analysis_generated_pairs_all_ids_distinct_delta_e_lt2.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import colour
from matplotlib.ticker import MaxNLocator

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
    add_axes_legend,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_TABLE = (
    PROJECT_ROOT / "outputs" / "aaa_final" /
    "generated_interpolated_mix_table_simple.csv"
)
REFERENCE_LT5_TABLE = (
    PROJECT_ROOT / "outputs" / "aaa_final" /
    "generated_interpolated_mix_table_delta_e_lt5_pairs_all_ids_distinct.csv"
)
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

OUTPUT_STEM = "findings_generated_pair_delta_e_distribution"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_SUMMARY = DATA_ANALYSIS_DIR / "analysis_generated_pair_delta_e_summary.csv"
OUTPUT_HISTOGRAM = DATA_ANALYSIS_DIR / "analysis_generated_pair_delta_e_histogram.csv"
OUTPUT_LT2 = (
    DATA_ANALYSIS_DIR /
    "analysis_generated_pairs_all_ids_distinct_delta_e_lt2.csv"
)

FORMULATION_COLUMNS = [
    "color_a_id", "color_a_axis", "color_a_value",
    "color_b_id", "color_b_axis", "color_b_value",
]
LAB_COLUMNS = ["mixed_L", "mixed_a", "mixed_b"]
REQUIRED_COLUMNS = FORMULATION_COLUMNS + LAB_COLUMNS
CHUNK_SIZE = 512
ZOOM_THRESHOLD = 2.0
REFERENCE_THRESHOLD = 5.0
ZOOM_BIN_WIDTH = 0.05
MAX_FULL_BINS = 120
MIN_FULL_BINS = 35
DELTA_E00_COLUMN = "ΔE₀₀"
DELTA_E76_COLUMN = "ΔE₇₆"


@dataclass
class PairwiseResult:
    distances: np.ndarray
    lt2_pairs: pd.DataFrame
    total_unordered_pairs: int


def read_input_table() -> pd.DataFrame:
    if not INPUT_TABLE.exists():
        raise FileNotFoundError(f"Input table not found: {INPUT_TABLE}")
    df = pd.read_csv(INPUT_TABLE, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input table is missing required columns: {missing}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Required formulation or Lab columns contain missing values.")
    labs = df[LAB_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(labs).all():
        raise ValueError("Lab columns contain non-finite values.")
    return df


def prefixed_pair_rows(
    df: pd.DataFrame,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    distances_e00: np.ndarray,
    distances_e76: np.ndarray,
) -> pd.DataFrame:
    columns = FORMULATION_COLUMNS + LAB_COLUMNS
    left = df.iloc[left_indices][columns].reset_index(drop=True).add_prefix("left_")
    right = df.iloc[right_indices][columns].reset_index(drop=True).add_prefix("right_")
    result = pd.concat([left, right], axis=1)
    result.insert(0, "left_row", left_indices.astype(int))
    result.insert(1, "right_row", right_indices.astype(int))
    result[DELTA_E00_COLUMN] = distances_e00.astype(float)
    result[DELTA_E76_COLUMN] = distances_e76.astype(float)
    return result


def compute_distinct_pairwise_distribution(df: pd.DataFrame) -> PairwiseResult:
    """Stream over row blocks and retain distances only for four-distinct-ID pairs."""
    labs = df[LAB_COLUMNS].to_numpy(dtype=np.float64)
    color_a = df["color_a_id"].astype(str).to_numpy()
    color_b = df["color_b_id"].astype(str).to_numpy()
    n = len(df)
    all_indices = np.arange(n)

    distance_blocks: list[np.ndarray] = []
    lt2_blocks: list[pd.DataFrame] = []

    for start in range(0, n, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n)
        row_indices = np.arange(start, end)
        ai = color_a[start:end, None]
        bi = color_b[start:end, None]
        aj = color_a[None, :]
        bj = color_b[None, :]

        keep = (
            (all_indices[None, :] > row_indices[:, None])
            & (ai != bi)
            & (aj != bj)
            & (ai != aj)
            & (ai != bj)
            & (bi != aj)
            & (bi != bj)
        )
        row_offsets, right_indices = np.nonzero(keep)
        if not len(right_indices):
            continue
        left_indices = row_offsets + start
        left_labs = labs[left_indices]
        right_labs = labs[right_indices]
        differences = left_labs - right_labs
        distances_e76 = np.sqrt(np.einsum("ij,ij->i", differences, differences))
        distances_e00 = np.asarray(
            colour.delta_E(left_labs, right_labs, method="CIE 2000"),
            dtype=np.float64,
        )
        distance_blocks.append(distances_e00.astype(np.float32))

        high_quality = distances_e00 < ZOOM_THRESHOLD
        if np.any(high_quality):
            left_lt2 = left_indices[high_quality]
            right_lt2 = right_indices[high_quality]
            lt2_blocks.append(
                prefixed_pair_rows(
                    df,
                    left_lt2,
                    right_lt2,
                    distances_e00[high_quality],
                    distances_e76[high_quality],
                )
            )

        print(
            f"Pairwise block {start:,}-{end - 1:,}: "
            f"{len(distances_e00):,} structurally distinct pairs"
        )

    if not distance_blocks:
        raise ValueError("No formulation pairs satisfy the four-distinct-ID condition.")
    distances = np.concatenate(distance_blocks)
    lt2_pairs = (
        pd.concat(lt2_blocks, ignore_index=True)
        if lt2_blocks else pd.DataFrame()
    )
    return PairwiseResult(
        distances=distances,
        lt2_pairs=lt2_pairs,
        total_unordered_pairs=n * (n - 1) // 2,
    )


def report_reference_note() -> int | None:
    if not REFERENCE_LT5_TABLE.exists():
        print(f"Reference <5 table not found; skipped validation: {REFERENCE_LT5_TABLE}")
        return None
    reference_rows = sum(1 for _ in REFERENCE_LT5_TABLE.open("r", encoding="utf-8-sig")) - 1
    print(
        f"Reference Delta E76 < {REFERENCE_THRESHOLD:g} table has {reference_rows:,} rows; "
        "not used for Delta E00 validation."
    )
    return reference_rows


def make_histogram_edges(distances: np.ndarray) -> np.ndarray:
    q25, q75 = np.percentile(distances, [25, 75])
    iqr = float(q75 - q25)
    span = float(distances.max() - distances.min())
    fd_width = 2.0 * iqr / np.cbrt(len(distances)) if iqr > 0 else 0.0
    suggested = int(np.ceil(span / fd_width)) if fd_width > 0 else MIN_FULL_BINS
    bin_count = int(np.clip(suggested, MIN_FULL_BINS, MAX_FULL_BINS))
    locator = MaxNLocator(nbins=7, min_n_ticks=5)
    nice_upper = float(locator.tick_values(0.0, float(distances.max()))[-1])
    return np.linspace(0.0, nice_upper, bin_count + 1)


def export_analysis_tables(
    df: pd.DataFrame,
    result: PairwiseResult,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    distances = result.distances
    full_edges = make_histogram_edges(distances)
    full_counts, _ = np.histogram(distances, bins=full_edges)
    histogram = pd.DataFrame({
        "bin_left": full_edges[:-1],
        "bin_right": full_edges[1:],
        "pair_count": full_counts,
        "pair_fraction": full_counts / len(distances),
    })
    histogram.to_csv(OUTPUT_HISTOGRAM, index=False, encoding="utf-8-sig")

    lt2 = result.lt2_pairs.sort_values(DELTA_E00_COLUMN, kind="stable").reset_index(drop=True)
    lt2.to_csv(OUTPUT_LT2, index=False, encoding="utf-8-sig")

    p25, median, p75, p95 = np.percentile(distances, [25, 50, 75, 95])
    summary: dict[str, float | int] = {
        "generated_formulations": int(len(df)),
        "all_unordered_pairs": int(result.total_unordered_pairs),
        "all_ids_distinct_pairs": int(len(distances)),
        "primary_metric": DELTA_E00_COLUMN,
        "ΔE₀₀_min": float(distances.min()),
        "ΔE₀₀_mean": float(distances.mean(dtype=np.float64)),
        "ΔE₀₀_p25": float(p25),
        "ΔE₀₀_median": float(median),
        "ΔE₀₀_p75": float(p75),
        "ΔE₀₀_p95": float(p95),
        "ΔE₀₀_max": float(distances.max()),
        "ΔE₀₀_lt2_count": int(np.count_nonzero(distances < 2.0)),
        "ΔE₀₀_lt2_percent": float(np.mean(distances < 2.0) * 100.0),
        "ΔE₀₀_lt1_count": int(np.count_nonzero(distances < 1.0)),
        "ΔE₀₀_lt1_percent": float(np.mean(distances < 1.0) * 100.0),
        "ΔE₀₀_lt3_5_count": int(np.count_nonzero(distances < 3.5)),
        "ΔE₀₀_lt3_5_percent": float(np.mean(distances < 3.5) * 100.0),
        "ΔE₀₀_lt5_count": int(np.count_nonzero(distances < 5.0)),
        "ΔE₀₀_lt5_percent": float(np.mean(distances < 5.0) * 100.0),
        "ΔE₀₀_lt6_count": int(np.count_nonzero(distances < 6.0)),
        "ΔE₀₀_lt6_percent": float(np.mean(distances < 6.0) * 100.0),
        "ΔE₀₀_lt12_count": int(np.count_nonzero(distances < 12.0)),
        "ΔE₀₀_lt12_percent": float(np.mean(distances < 12.0) * 100.0),
        "full_histogram_bins": int(len(full_counts)),
        "full_histogram_upper": float(full_edges[-1]),
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_SUMMARY, index=False, encoding="utf-8-sig")
    return summary, histogram


def draw_full_distribution(
    ax: plt.Axes,
    distances: np.ndarray,
    histogram: pd.DataFrame,
    summary: dict[str, float | int],
) -> None:
    left = histogram["bin_left"].to_numpy(dtype=float)
    widths = histogram["bin_right"].to_numpy(dtype=float) - left
    fractions = histogram["pair_fraction"].to_numpy(dtype=float) * 100.0
    ax.bar(left, fractions, width=widths, align="edge", color="#6E9FC7",
           edgecolor="white", linewidth=0.35, alpha=0.90)
    lines = [
        ("ΔE₀₀_mean", "Mean", "#A33D32", "-"),
        ("ΔE₀₀_median", "Median", "#183A5A", "-"),
        ("ΔE₀₀_p75", "P75", "#5A7D47", "--"),
        ("ΔE₀₀_p95", "P95", "#6F4A8E", "--"),
    ]
    for key, label, color, linestyle in lines:
        value = float(summary[key])
        ax.axvline(value, color=color, linestyle=linestyle, linewidth=1.6,
                   label=f"{label} = {value:.2f}")
    ax.set_xlim(0.0, float(histogram["bin_right"].iloc[-1]))
    ax.set_xlabel(r"Pairwise $\Delta E_{00}$")
    ax.set_ylabel("Pair fraction per bin (%)")
    ax.set_title("(a) Full Pairwise Color-Distance Distribution", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    add_axes_legend(ax, ncol=1, loc="upper right")
    ax.text(
        0.03, 0.96,
        f"{int(summary['generated_formulations']):,} formulations; "
        f"N = {len(distances):,} four-ID-distinct pairs",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=FONT_SIZE_ANNOTATION,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
    )


def draw_cumulative_near_match_rate(
    ax: plt.Axes,
    distances: np.ndarray,
) -> None:
    thresholds = np.array([1.0, 2.0, 3.5, 6.0], dtype=float)
    x_curve = np.linspace(0.0, 6.0, 241)
    sorted_distances = np.sort(distances)
    cumulative_counts = np.searchsorted(sorted_distances, x_curve, side="left")
    cumulative_percent = cumulative_counts / len(distances) * 100.0
    threshold_counts = np.searchsorted(sorted_distances, thresholds, side="left")
    threshold_percent = threshold_counts / len(distances) * 100.0

    ax.plot(x_curve, cumulative_percent, color="#356E9A", linewidth=2.2, zorder=2)
    ax.fill_between(x_curve, cumulative_percent, 0, color="#C7DDEB", alpha=0.55, zorder=1)
    colors = ["#4D8B62", "#D08035", "#8A5A9B", "#A33D32"]
    for threshold, count, percent, color in zip(
        thresholds, threshold_counts, threshold_percent, colors
    ):
        ax.scatter([threshold], [percent], s=48, color=color, edgecolors="white",
                   linewidths=0.7, zorder=4,
                   label=f"<{threshold:g}: {int(count):,} pairs ({percent:.3f}%)")
        ax.axvline(threshold, color=color, linestyle=":", linewidth=1.0, alpha=0.65)
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"$\Delta E_{00}$ threshold")
    ax.set_ylabel("Cumulative pair fraction (%)")
    ax.set_title("(b) Cumulative Near-Match Rate", pad=12)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.32)
    add_axes_legend(ax, ncol=1, loc="upper left")
    ax.text(
        0.97, 0.06, f"Denominator: N = {len(distances):,} pairs",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=FONT_SIZE_ANNOTATION,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
    )


def draw_zoom_distribution(
    ax: plt.Axes,
    distances: np.ndarray,
    summary: dict[str, float | int],
) -> None:
    zoom = distances[distances < ZOOM_THRESHOLD]
    edges = np.arange(0.0, ZOOM_THRESHOLD + ZOOM_BIN_WIDTH, ZOOM_BIN_WIDTH)
    ax.hist(zoom, bins=edges, color="#D88A45", edgecolor="white",
            linewidth=0.55, alpha=0.92)
    median = float(np.median(zoom))
    mean = float(np.mean(zoom))
    ax.axvline(mean, color="#A33D32", linewidth=1.7, label=f"Mean = {mean:.2f}")
    ax.axvline(median, color="#183A5A", linewidth=1.7,
               label=f"Median = {median:.2f}")
    ax.set_xlim(0.0, ZOOM_THRESHOLD)
    ax.set_xlabel(r"Pairwise $\Delta E_{00}$")
    ax.set_ylabel("Formulation-pair count")
    ax.set_title(r"(c) High-Similarity Pairs ($\Delta E_{00}<2$)", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    add_axes_legend(ax, ncol=1, loc="upper left")
    ax.text(
        0.97, 0.96,
        f"n = {len(zoom):,}\n{float(summary['ΔE₀₀_lt2_percent']):.3f}% of all pairs",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=FONT_SIZE_ANNOTATION,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
    )


def make_figure(
    result: PairwiseResult,
    summary: dict[str, float | int],
    histogram: pd.DataFrame,
) -> None:
    fig, axes = make_full_width_three_panel_figure()
    draw_full_distribution(axes[0], result.distances, histogram, summary)
    draw_cumulative_near_match_rate(axes[1], result.distances)
    draw_zoom_distribution(axes[2], result.distances, summary)

    for ax in axes:
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_flexible_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)


def main() -> None:
    for directory in (DATA_ANALYSIS_DIR, DATA_IMAGE_DIR, DATA_DESIGN_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Reading: {INPUT_TABLE}")
    df = read_input_table()
    print(f"Generated formulations: {len(df):,}")
    result = compute_distinct_pairwise_distribution(df)
    report_reference_note()
    if result.lt2_pairs.empty:
        raise ValueError("No Delta E00 < 2 pairs were found; panel (c) cannot be drawn.")

    summary, histogram = export_analysis_tables(df, result)
    make_figure(result, summary, histogram)

    print(f"Four-ID-distinct pairs: {len(result.distances):,}")
    print(f"Delta E00 < 2 pairs: {len(result.lt2_pairs):,}")
    print(f"Saved: {OUTPUT_SUMMARY}")
    print(f"Saved: {OUTPUT_HISTOGRAM}")
    print(f"Saved: {OUTPUT_LT2}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
