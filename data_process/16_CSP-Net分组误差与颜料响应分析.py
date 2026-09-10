# -*- coding: utf-8 -*-
"""CSP-Net validation-set grouped error and pigment-associated analysis."""

from __future__ import annotations

import re
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import colour
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
    FONT_SIZE_FOOTNOTE,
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
CHECKPOINT = PROJECT_ROOT / "outputs" / "aaa_final" / "best.pt"
ANALYZE_ERRORS_SCRIPT = PROJECT_ROOT / "scripts" / "analyze_errors.py"
VALIDATION_DIR = PROJECT_ROOT / "outputs" / "aaa_final" / "validation_analysis"
RAW_VALIDATION_CSV = VALIDATION_DIR / "per_sample_val.csv"

DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

OUTPUT_PER_SAMPLE = DATA_ANALYSIS_DIR / "validation_per_sample_predictions.csv"
OUTPUT_GROUP_ERROR = DATA_ANALYSIS_DIR / "group_error_summary.csv"
OUTPUT_GROUP_AXIS = DATA_ANALYSIS_DIR / "group_axis_error_summary.csv"
OUTPUT_BOOTSTRAP = DATA_ANALYSIS_DIR / "group_bootstrap_ci.csv"
OUTPUT_TESTS = DATA_ANALYSIS_DIR / "group_statistical_tests.csv"
OUTPUT_BALANCED = DATA_ANALYSIS_DIR / "balanced_resampling_summary.csv"
OUTPUT_BALANCED_ITERATIONS = DATA_ANALYSIS_DIR / "balanced_resampling_iterations.csv"
OUTPUT_PIGMENT = DATA_ANALYSIS_DIR / "pigment_associated_error.csv"
OUTPUT_PAIR = DATA_ANALYSIS_DIR / "pigment_pair_error.csv"
OUTPUT_WORST = DATA_ANALYSIS_DIR / "worst_10_samples.csv"
OUTPUT_STEM = "cspnet_grouped_validation_error_analysis"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.png"

RANDOM_SEED = 20260715
BOOTSTRAP_ITERATIONS = 10_000
BALANCED_ITERATIONS = 1_000
GROUP_ORDER = ["MM", "MP", "PP"]
GROUP_COLORS = {"MM": "#B9825A", "MP": "#668FB5", "PP": "#6F9B73"}
PIGMENT_PATTERN = re.compile(r"^(C(?:1[0-2]|[1-9]))(?:-|$)", re.IGNORECASE)

ERROR_METRICS = ["mae_Lab", "delta_e76", "delta_e00"]
AXIS_METRICS = [
    "abs_error_L", "abs_error_a", "abs_error_b",
    "error_L", "error_a", "error_b",
]
ALL_METRICS = ERROR_METRICS + AXIS_METRICS
DELTA_METRIC_DISPLAY = {
    "delta_e76": "ΔE₇₆",
    "delta_e00": "ΔE₀₀",
}
DELTA_COLUMN_DISPLAY = {
    "delta_e76": "ΔE₇₆",
    "delta_e00": "ΔE₀₀",
    "mean_delta_e76": "mean_ΔE₇₆",
    "median_delta_e76": "median_ΔE₇₆",
    "P90_delta_e76": "P90_ΔE₇₆",
    "max_delta_e76": "max_ΔE₇₆",
    "mean_delta_e00": "mean_ΔE₀₀",
    "median_delta_e00": "median_ΔE₀₀",
    "P90_delta_e00": "P90_ΔE₀₀",
    "max_delta_e00": "max_ΔE₀₀",
}


def ensure_validation_predictions() -> None:
    if RAW_VALIDATION_CSV.exists():
        return
    command = [
        sys.executable, str(ANALYZE_ERRORS_SCRIPT),
        "--checkpoint", str(CHECKPOINT),
        "--split", "val",
        "--output-dir", str(VALIDATION_DIR),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def base_pigment(value: object) -> str:
    match = PIGMENT_PATTERN.match(str(value).strip())
    if not match:
        raise ValueError(f"Unable to parse pigment class from: {value!r}")
    return match.group(1).upper()


def pigment_number(value: str) -> int:
    return int(value[1:])


def sample_group(pigment_a: str, pigment_b: str) -> str:
    a_mineral = pigment_number(pigment_a) <= 7
    b_mineral = pigment_number(pigment_b) <= 7
    if a_mineral and b_mineral:
        return "MM"
    if a_mineral != b_mineral:
        return "MP"
    return "PP"


def load_validation_predictions() -> pd.DataFrame:
    ensure_validation_predictions()
    df = pd.read_csv(RAW_VALIDATION_CSV, encoding="utf-8-sig").rename(
        columns={"label": "sample_id", "err_L": "error_L",
                 "err_a": "error_a", "err_b": "error_b"}
    )
    required = {
        "sample_id", "color_a", "color_b",
        "true_L", "true_a", "true_b", "pred_L", "pred_a", "pred_b",
        "mae_Lab", "delta_e76",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Validation table is missing columns: {sorted(missing)}")

    df["pigment_a"] = df["color_a"].map(base_pigment)
    df["pigment_b"] = df["color_b"].map(base_pigment)
    df["group"] = [sample_group(a, b) for a, b in zip(df.pigment_a, df.pigment_b)]
    df["pigment_pair"] = [
        "+".join(sorted((a, b), key=pigment_number))
        for a, b in zip(df.pigment_a, df.pigment_b)
    ]
    for axis in ("L", "a", "b"):
        df[f"error_{axis}"] = df[f"pred_{axis}"] - df[f"true_{axis}"]
        df[f"abs_error_{axis}"] = df[f"error_{axis}"].abs()
    df["mae_Lab"] = df[["abs_error_L", "abs_error_a", "abs_error_b"]].mean(axis=1)
    df["delta_e76"] = np.sqrt(
        np.square(df[["error_L", "error_a", "error_b"]]).sum(axis=1)
    )
    true_labs = df[["true_L", "true_a", "true_b"]].to_numpy(dtype=float)
    pred_labs = df[["pred_L", "pred_a", "pred_b"]].to_numpy(dtype=float)
    df["delta_e00"] = np.asarray(
        colour.delta_E(pred_labs, true_labs, method="CIE 2000"),
        dtype=float,
    )
    if set(df["group"]) != set(GROUP_ORDER):
        raise ValueError(f"Expected MM, MP, PP groups; found {sorted(df['group'].unique())}")
    return df


def descriptive(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "N": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
        "IQR": float(q75 - q25),
        "P90": float(np.percentile(values, 90)),
        "P95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def bootstrap_mean_median(
    values: np.ndarray, rng: np.random.Generator,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, tuple[float, float, float]]:
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    samples = values[indices]
    mean_samples = samples.mean(axis=1)
    median_samples = np.median(samples, axis=1)
    return {
        "mean": (
            float(np.mean(values)),
            float(np.percentile(mean_samples, 2.5)),
            float(np.percentile(mean_samples, 97.5)),
        ),
        "median": (
            float(np.median(values)),
            float(np.percentile(median_samples, 2.5)),
            float(np.percentile(median_samples, 97.5)),
        ),
    }


def grouped_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_SEED)
    error_rows: list[dict[str, object]] = []
    axis_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        subset = df[df["group"] == group]
        for metric in ALL_METRICS:
            values = subset[metric].to_numpy(float)
            row = {"group": group, "metric": metric, **descriptive(values)}
            (error_rows if metric in ERROR_METRICS else axis_rows).append(row)
            cis = bootstrap_mean_median(values, rng)
            for estimator, (estimate, ci_low, ci_high) in cis.items():
                bootstrap_rows.append({
                    "group": group, "metric": metric, "estimator": estimator,
                    "N": len(values), "estimate": estimate,
                    "ci95_low": ci_low, "ci95_high": ci_high,
                    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                    "seed": RANDOM_SEED,
                })
    return pd.DataFrame(error_rows), pd.DataFrame(axis_rows), pd.DataFrame(bootstrap_rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    differences = x[:, None] - y[None, :]
    return float((np.count_nonzero(differences > 0) - np.count_nonzero(differences < 0)) /
                 differences.size)


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(p) - rank) * p[index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(running, 1.0)
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    values = {group: df.loc[df.group == group, "delta_e76"].to_numpy(float)
              for group in GROUP_ORDER}
    kw = stats.kruskal(*(values[group] for group in GROUP_ORDER))
    rows: list[dict[str, object]] = [{
        "test_family": "omnibus", "test": "Kruskal-Wallis",
        "group_1": "MM", "group_2": "MP", "group_3": "PP",
        "statistic": float(kw.statistic), "p_raw": float(kw.pvalue),
        "p_holm": np.nan, "cliffs_delta": np.nan,
        "significant_0_05": bool(kw.pvalue < 0.05),
    }]
    if kw.pvalue < 0.05:
        pair_rows: list[dict[str, object]] = []
        raw_p: list[float] = []
        for group_1, group_2 in combinations(GROUP_ORDER, 2):
            result = stats.mannwhitneyu(values[group_1], values[group_2], alternative="two-sided")
            raw_p.append(float(result.pvalue))
            pair_rows.append({
                "test_family": "post_hoc", "test": "Mann-Whitney U",
                "group_1": group_1, "group_2": group_2, "group_3": "",
                "statistic": float(result.statistic), "p_raw": float(result.pvalue),
                "cliffs_delta": cliffs_delta(values[group_1], values[group_2]),
            })
        adjusted = holm_adjust(raw_p)
        for row, p_holm in zip(pair_rows, adjusted):
            row["p_holm"] = p_holm
            row["significant_0_05"] = bool(p_holm < 0.05)
        rows.extend(pair_rows)
    return pd.DataFrame(rows)


def balanced_resampling(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_SEED + 1)
    grouped = {group: df.loc[df.group == group, "delta_e76"].to_numpy(float)
               for group in GROUP_ORDER}
    n_min = min(len(values) for values in grouped.values())
    rows: list[dict[str, object]] = []
    for iteration in range(BALANCED_ITERATIONS):
        statistics_by_group: dict[str, tuple[float, float]] = {}
        for group in GROUP_ORDER:
            sample = rng.choice(grouped[group], size=n_min, replace=False)
            statistics_by_group[group] = (float(np.mean(sample)), float(np.median(sample)))
        max_mean = max(value[0] for value in statistics_by_group.values())
        max_median = max(value[1] for value in statistics_by_group.values())
        for group, (mean_value, median_value) in statistics_by_group.items():
            rows.append({
                "iteration": iteration + 1, "group": group, "n_per_group": n_min,
                "mean_delta_e76": mean_value, "median_delta_e76": median_value,
                "highest_mean": int(np.isclose(mean_value, max_mean)),
                "highest_median": int(np.isclose(median_value, max_median)),
                "seed": RANDOM_SEED + 1,
            })
    iterations_df = pd.DataFrame(rows)
    summary_rows: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        subset = iterations_df[iterations_df.group == group]
        for estimator, column, highest_column in (
            ("mean", "mean_delta_e76", "highest_mean"),
            ("median", "median_delta_e76", "highest_median"),
        ):
            values = subset[column].to_numpy(float)
            summary_rows.append({
                "group": group, "estimator": estimator, "n_per_group": n_min,
                "resampling_iterations": BALANCED_ITERATIONS,
                "distribution_mean": float(np.mean(values)),
                "distribution_median": float(np.median(values)),
                "ci95_low": float(np.percentile(values, 2.5)),
                "ci95_high": float(np.percentile(values, 97.5)),
                "highest_error_proportion": float(subset[highest_column].mean()),
                "seed": RANDOM_SEED + 1,
            })
    return pd.DataFrame(summary_rows), iterations_df


def pigment_associated_summary(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED + 2)
    rows: list[dict[str, object]] = []
    for number in range(1, 13):
        pigment = f"C{number}"
        subset = df[(df.pigment_a == pigment) | (df.pigment_b == pigment)]
        values_e76 = subset.delta_e76.to_numpy(float)
        values_e00 = subset.delta_e00.to_numpy(float)
        cis = bootstrap_mean_median(values_e76, rng)
        rows.append({
            "pigment": pigment, "N_associated_samples": len(subset),
            "mean_delta_e76": float(np.mean(values_e76)),
            "mean_ci95_low": cis["mean"][1], "mean_ci95_high": cis["mean"][2],
            "median_delta_e76": float(np.median(values_e76)),
            "mean_delta_e00": float(np.mean(values_e00)),
            "median_delta_e00": float(np.median(values_e00)),
            "median_ci95_low": cis["median"][1], "median_ci95_high": cis["median"][2],
            "mean_signed_error_L": float(subset.error_L.mean()),
            "mean_signed_error_a": float(subset.error_a.mean()),
            "mean_signed_error_b": float(subset.error_b.mean()),
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS, "seed": RANDOM_SEED + 2,
            "independence_note": "Samples may contribute to two pigments; rows are not independent.",
        })
    return pd.DataFrame(rows)


def pigment_pair_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair, subset in df.groupby("pigment_pair", sort=False):
        values_e76 = subset.delta_e76.to_numpy(float)
        values_e00 = subset.delta_e00.to_numpy(float)
        rows.append({
            "pigment_pair": pair, "N": len(values_e76),
            "mean_delta_e76": float(np.mean(values_e76)),
            "median_delta_e76": float(np.median(values_e76)),
            "P90_delta_e76": float(np.percentile(values_e76, 90)),
            "max_delta_e76": float(np.max(values_e76)),
            "mean_delta_e00": float(np.mean(values_e00)),
            "median_delta_e00": float(np.median(values_e00)),
            "P90_delta_e00": float(np.percentile(values_e00, 90)),
            "max_delta_e00": float(np.max(values_e00)),
            "evidence_level": "case-level evidence" if len(values_e76) < 3 else "group-level descriptive",
        })
    return pd.DataFrame(rows).sort_values(
        ["mean_delta_e76", "N"], ascending=[False, False]
    ).reset_index(drop=True)


def display_delta_names(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "metric" in result.columns:
        result["metric"] = result["metric"].replace(DELTA_METRIC_DISPLAY)
    return result.rename(columns=DELTA_COLUMN_DISPLAY)


def draw_group_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    rng = np.random.default_rng(RANDOM_SEED + 3)
    data = [df.loc[df.group == group, "delta_e76"].to_numpy(float) for group in GROUP_ORDER]
    positions = np.arange(1, 4)
    boxes = ax.boxplot(
        data, positions=positions, widths=0.52, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.6},
        whiskerprops={"linewidth": 1.0}, capprops={"linewidth": 1.0},
    )
    for box, group in zip(boxes["boxes"], GROUP_ORDER):
        box.set_facecolor(GROUP_COLORS[group]); box.set_alpha(0.38)
    for position, group, values in zip(positions, GROUP_ORDER, data):
        jitter = rng.uniform(-0.18, 0.18, len(values))
        ax.scatter(position + jitter, values, s=24, color=GROUP_COLORS[group],
                   edgecolors="white", linewidths=0.35, alpha=0.78, zorder=3)
        ax.text(position, max(values) + 0.7, f"N={len(values)}", ha="center", va="bottom",
                fontsize=FONT_SIZE_ANNOTATION)
    ax.set_xticks(positions, GROUP_ORDER)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0, max(max(values) for values in data) + 2.5)
    ax.set_xlabel("Pigment-pair group")
    ax.set_ylabel(r"Validation $\Delta E_{76}$")
    ax.set_title("(a) Grouped Validation Error", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.35)


def draw_pigment_panel(ax: plt.Axes, pigment: pd.DataFrame) -> None:
    x = np.arange(1, 13)
    mean = pigment.mean_delta_e76.to_numpy(float)
    low = pigment.mean_ci95_low.to_numpy(float)
    high = pigment.mean_ci95_high.to_numpy(float)
    counts = pigment.N_associated_samples.to_numpy(float)
    sizes = 55 + 145 * (counts - counts.min()) / max(counts.max() - counts.min(), 1)
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none",
                ecolor="#365D7A", elinewidth=1.5, capsize=3, zorder=2)
    ax.scatter(x, mean, s=sizes, color="#6E9FC7", edgecolors="#264A64",
               linewidths=0.8, alpha=0.90, zorder=3)
    ax.set_xticks(x, [f"C{i}" for i in x])
    ax.set_xlim(0.4, 12.6)
    ax.set_xlabel("Associated pigment")
    ax.set_ylabel(r"Mean $\Delta E_{76}$")
    ax.set_title("(b) Pigment-Associated Error", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.text(0.03, 0.97, "Point area encodes associated N",
            transform=ax.transAxes, ha="left", va="top", fontsize=FONT_SIZE_FOOTNOTE)


def draw_heatmap_panel(ax: plt.Axes, worst: pd.DataFrame) -> None:
    matrix = worst[["error_L", "error_a", "error_b"]].to_numpy(float)
    vmax = float(np.max(np.abs(matrix)))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                      aspect="auto", interpolation="nearest")
    ax.set_xticks([0, 1, 2], ["error L*", "error a*", "error b*"])
    ax.set_yticks(np.arange(len(worst)), worst.sample_id)
    ax.set_xlabel("Signed Lab error")
    ax.set_ylabel("")
    ax.set_title("(c) Largest-Error Samples", pad=12)
    annotation_size = 9
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            color = "white" if abs(value) > vmax * 0.52 else "black"
            ax.text(column, row, f"{value:.1f}", ha="center", va="center",
                    fontsize=annotation_size, color=color)


def make_figure(df: pd.DataFrame, pigment: pd.DataFrame, worst: pd.DataFrame) -> None:
    fig, axes = make_full_width_three_panel_figure()
    draw_group_panel(axes[0], df)
    draw_pigment_panel(axes[1], pigment)
    draw_heatmap_panel(axes[2], worst)
    for index, ax in enumerate(axes):
        apply_axis_typography(ax)
        if index < 2:
            apply_fixed_y_label_position(ax)
        apply_flexible_panel_box(ax)
        thin_overlapping_ticks(fig, ax)
    axes[2].tick_params(axis="y", labelsize=FONT_SIZE_FOOTNOTE)
    axes[2].tick_params(axis="x", labelsize=FONT_SIZE_FOOTNOTE)
    axes[1].set_xticks(np.arange(1, 13), [f"C{i}" for i in range(1, 13)])
    axes[1].tick_params(axis="x", labelsize=FONT_SIZE_FOOTNOTE, labelrotation=45)
    apply_fixed_y_label_position(axes[1], x=-0.035)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)


def main() -> None:
    for directory in (DATA_ANALYSIS_DIR, DATA_IMAGE_DIR, DATA_DESIGN_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    df = load_validation_predictions()
    group_error, group_axis, bootstrap = grouped_summaries(df)
    tests = statistical_tests(df)
    balanced, balanced_iterations = balanced_resampling(df)
    pigment = pigment_associated_summary(df)
    pigment_pairs = pigment_pair_summary(df)
    worst = df.nlargest(10, "delta_e76").copy()

    display_delta_names(df).to_csv(OUTPUT_PER_SAMPLE, index=False, encoding="utf-8-sig")
    display_delta_names(group_error).to_csv(OUTPUT_GROUP_ERROR, index=False, encoding="utf-8-sig")
    group_axis.to_csv(OUTPUT_GROUP_AXIS, index=False, encoding="utf-8-sig")
    display_delta_names(bootstrap).to_csv(OUTPUT_BOOTSTRAP, index=False, encoding="utf-8-sig")
    tests.to_csv(OUTPUT_TESTS, index=False, encoding="utf-8-sig")
    display_delta_names(balanced).to_csv(OUTPUT_BALANCED, index=False, encoding="utf-8-sig")
    display_delta_names(balanced_iterations).to_csv(OUTPUT_BALANCED_ITERATIONS, index=False, encoding="utf-8-sig")
    display_delta_names(pigment).to_csv(OUTPUT_PIGMENT, index=False, encoding="utf-8-sig")
    display_delta_names(pigment_pairs).to_csv(OUTPUT_PAIR, index=False, encoding="utf-8-sig")
    display_delta_names(worst).to_csv(OUTPUT_WORST, index=False, encoding="utf-8-sig")
    make_figure(df, pigment, worst)

    print(f"Validation samples: {len(df)}")
    print("Group sizes:", df.group.value_counts().reindex(GROUP_ORDER).to_dict())
    print(f"Saved analysis tables in: {DATA_ANALYSIS_DIR}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
