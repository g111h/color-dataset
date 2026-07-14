# -*- coding: utf-8 -*-
"""
绢布基底一致性验证

功能：
1. 读取 data_analysis/Lab基底总表.csv 中 7 个 silk 基底样本（silk-01 至 silk-07）的 200-800nm 光谱列。
2. 使用 corrected_reflectance = reflectance / baseline * 100 做逐波长 baseline 归一化。
3. 绘制 380-780nm 可见光反射率曲线重叠图：灰线为单个样本，红线为平均曲线。
4. 基于 L*a*b* 计算 7 个样本两两 ΔE*ab，并绘制箱线散点图。
"""

from itertools import combinations
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from paper_figure_layout import (
    adaptive_scatter_size,
    FIG_W,
    FONT_SIZE_ANNOTATION,
    FONT_SIZE_PANEL_TITLE,
    FONT_SIZE_TICK,
    FONT_WEIGHT_PANEL_TITLE,
    FULL_THREE_PANEL_FIG_H,
    FULL_THREE_PANEL_MARGIN_BOTTOM,
    FULL_THREE_PANEL_MARGIN_TOP,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
    apply_legend_typography,
    atlas_visible_x_bounds,
    format_panel_title,
    place_legend_avoiding_content,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

# ===================== 1. 路径配置 =====================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_ANALYSIS_DIR / "Lab基底总表.csv"

SPECTRUM_STATS_FILE = DATA_ANALYSIS_DIR / "method_silk_substrate_spectral_consistency.csv"
DELTA_E_DETAIL_FILE = DATA_ANALYSIS_DIR / "method_silk_substrate_pairwise_delta_e_details.csv"
DELTA_E_STATS_FILE = DATA_ANALYSIS_DIR / "method_silk_substrate_pairwise_delta_e_summary.csv"

COMBINED_FIG_SVG = DATA_DESIGN_DIR / "method_silk_substrate_consistency.svg"
COMBINED_FIG_PDF = DATA_IMAGE_DIR / "method_silk_substrate_consistency.pdf"

SPECTRUM_WAVELENGTHS = list(range(380, 781))
EXPECTED_SILK_SAMPLE_COUNT = 7
EXPECTED_SILK_LABELS = [f"silk-{index:02d}" for index in range(1, EXPECTED_SILK_SAMPLE_COUNT + 1)]


def read_csv_with_encoding(path: Path):
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV读取失败: {path}")


def load_base_table():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"未找到基底总表: {INPUT_FILE}")

    df = read_csv_with_encoding(INPUT_FILE)
    df.columns = df.columns.str.strip()
    required_cols = ["Label", "L", "a", "b"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"基底总表缺少必要列: {missing_cols}")

    df = df.sort_values("Label").reset_index(drop=True)
    labels = df["Label"].astype(str).tolist()
    if len(df) != EXPECTED_SILK_SAMPLE_COUNT or labels != EXPECTED_SILK_LABELS:
        raise ValueError(
            "基底一致性验证当前应只包含 7 个样本 silk-01 至 silk-07；"
            f"当前读取 {len(df)} 个: {labels}"
        )
    print(f"成功读取基底样本: {len(df)} 个")
    return df


def build_corrected_spectrum(df: pd.DataFrame):
    corrected_columns: dict[str, pd.Series] = {"Label": df["Label"]}

    for wavelength in SPECTRUM_WAVELENGTHS:
        reflectance_col = f"{wavelength}nm_reflectance"
        baseline_col = f"{wavelength}nm_baseline"

        if reflectance_col not in df.columns or baseline_col not in df.columns:
            raise ValueError(f"缺少 {wavelength}nm 的 reflectance/baseline 列")

        reflectance = pd.to_numeric(df[reflectance_col], errors="coerce")
        baseline = pd.to_numeric(df[baseline_col], errors="coerce")
        corrected_columns[f"{wavelength}nm"] = reflectance / baseline * 100.0

    return pd.DataFrame(corrected_columns)


def save_spectrum_stats(corrected: pd.DataFrame):
    value_cols = [f"{wavelength}nm" for wavelength in SPECTRUM_WAVELENGTHS]
    values = corrected[value_cols].to_numpy(dtype=float)

    stats = pd.DataFrame({
        "wavelength_nm": SPECTRUM_WAVELENGTHS,
        "mean_corrected_reflectance": np.nanmean(values, axis=0),
        "std_corrected_reflectance": np.nanstd(values, axis=0, ddof=1),
        "min_corrected_reflectance": np.nanmin(values, axis=0),
        "max_corrected_reflectance": np.nanmax(values, axis=0),
    })
    stats["range_corrected_reflectance"] = (
        stats["max_corrected_reflectance"] - stats["min_corrected_reflectance"]
    )
    stats = stats.round(12)
    stats.to_csv(SPECTRUM_STATS_FILE, index=False, encoding="utf-8-sig")
    return stats


def draw_spectrum_panel(ax: plt.Axes, corrected: pd.DataFrame, stats: pd.DataFrame):
    labels = corrected["Label"].tolist()
    value_cols = [f"{wavelength}nm" for wavelength in SPECTRUM_WAVELENGTHS]
    values = corrected[value_cols].to_numpy(dtype=float)
    mean_curve = stats["mean_corrected_reflectance"].to_numpy(dtype=float)

    for index, (label, curve) in enumerate(zip(labels, values)):
        ax.plot(
            SPECTRUM_WAVELENGTHS,
            curve,
            color="#6F6F6F",
            linewidth=1.15,
            alpha=0.58,
            label=f"Individual spectra (n={len(labels)})" if index == 0 else "_nolegend_",
        )

    ax.plot(
        SPECTRUM_WAVELENGTHS,
        mean_curve,
        color="#C92A2A",
        linewidth=2.6,
        label=f"Mean reflectance (n={len(labels)})",
        zorder=10,
    )

    ax.set_title("")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    ax.set_xlim(380, 780)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.35)
    place_legend_avoiding_content(ax, split_if_needed=True, framealpha=0.92)


def compute_pairwise_delta_e(df: pd.DataFrame):
    lab = df[["L", "a", "b"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    labels = df["Label"].astype(str).tolist()

    rows = []
    for i, j in combinations(range(len(labels)), 2):
        delta_e = float(np.linalg.norm(lab[i] - lab[j]))
        rows.append({
            "Label_A": labels[i],
            "Label_B": labels[j],
            "Delta_E_ab": delta_e,
        })

    detail = pd.DataFrame(rows)
    stats = pd.DataFrame([{
        "sample_count": len(labels),
        "pairwise_count": len(detail),
        "mean_delta_e": detail["Delta_E_ab"].mean(),
        "std_delta_e": detail["Delta_E_ab"].std(ddof=1),
        "median_delta_e": detail["Delta_E_ab"].median(),
        "min_delta_e": detail["Delta_E_ab"].min(),
        "max_delta_e": detail["Delta_E_ab"].max(),
        "all_pairwise_delta_e_less_than_1": bool((detail["Delta_E_ab"] < 1.0).all()),
    }])

    detail["Delta_E_ab"] = detail["Delta_E_ab"].round(12)
    stats = stats.round(12)
    detail.to_csv(DELTA_E_DETAIL_FILE, index=False, encoding="utf-8-sig")
    stats.to_csv(DELTA_E_STATS_FILE, index=False, encoding="utf-8-sig")
    return detail, stats


def draw_delta_e_panel(ax: plt.Axes, detail: pd.DataFrame, stats: pd.DataFrame):
    values = detail["Delta_E_ab"].to_numpy(dtype=float)
    mean_delta_e = float(stats.loc[0, "mean_delta_e"])
    min_delta_e = float(stats.loc[0, "min_delta_e"])
    max_delta_e = float(stats.loc[0, "max_delta_e"])
    pairwise_count = int(stats.loc[0, "pairwise_count"])

    ax.boxplot(
        [values],
        positions=[1],
        widths=0.32,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        boxprops=dict(facecolor="#D7E8F7", edgecolor="#3A6EA5", linewidth=1.6),
        medianprops=dict(color="#1C3D5A", linewidth=2.0),
        meanprops=dict(color="#C92A2A", linewidth=2.0, linestyle="-"),
        whiskerprops=dict(color="#3A6EA5", linewidth=1.4),
        capprops=dict(color="#3A6EA5", linewidth=1.4),
        flierprops=dict(marker="o", markerfacecolor="#8FB8DE", markeredgecolor="white", markersize=5, alpha=0.75),
    )

    rng = np.random.default_rng(42)
    jitter_x = 1 + rng.uniform(-0.09, 0.09, size=len(values))
    point_size = adaptive_scatter_size(ax.figure, ax, len(values))
    ax.scatter(
        jitter_x,
        values,
        s=point_size,
        color="#4D95C7",
        edgecolors="white",
        linewidths=0.8,
        alpha=0.86,
        zorder=4,
    )

    summary_lines = [
        ("Mean", mean_delta_e, "#C92A2A", "-", 2.0),
        ("Min", min_delta_e, "#495057", "--", 1.9),
        ("Max", max_delta_e, "#F08C00", "--", 2.0),
    ]
    for name, value, color, linestyle, linewidth in summary_lines:
        ax.axhline(
            value,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=0.82,
            zorder=2,
        )

    ax.set_title("")
    ax.set_xlim(0.55, 1.45)
    y_upper = max(1.08, max_delta_e * 1.18)
    ax.set_ylim(0, y_upper)
    line_label_offsets = {
        "Mean": 0.052,
        "Min": 0.040,
        "Max": -0.035,
    }
    for name, value, color, _linestyle, _linewidth in summary_lines:
        ax.annotate(
            f"{name} = {value:.4f}",
            xy=(0.57, value),
            xytext=(0.57, value + y_upper * line_label_offsets[name]),
            ha="left",
            va="center",
            fontsize=FONT_SIZE_ANNOTATION,
            color=color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 1.6,
            },
            zorder=6,
        )
    point_note_index = int(np.argmax(jitter_x))
    ax.annotate(
        f"Pairwise values\n(n={pairwise_count})",
        xy=(jitter_x[point_note_index], values[point_note_index]),
        xytext=(5, -14),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=FONT_SIZE_ANNOTATION,
        color="#4D95C7",
        zorder=6,
    )
    ax.set_xticks([1])
    ax.set_xticklabels(["Silk substrates"])
    ax.set_ylabel("Pairwise ΔE*ab")
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)


def draw_sample_color_panel(ax: plt.Axes, df: pd.DataFrame):
    labels = df["Label"].astype(str).tolist()
    lab = df[["L", "a", "b"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    colors = np.clip(colour.XYZ_to_sRGB(colour.Lab_to_XYZ(lab)), 0.0, 1.0)

    n_rows = len(labels)
    for index, (label, color) in enumerate(zip(labels, colors)):
        y = n_rows - 1 - index
        ax.add_patch(Rectangle(
            (0.25, y + 0.14), 0.70, 0.72,
            facecolor=color, edgecolor="#555555", linewidth=1.0,
        ))
        ax.text(0.21, y + 0.50, label, ha="right", va="center", fontsize=FONT_SIZE_TICK)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, n_rows)
    ax.set_title("")
    ax.set_axis_off()


def add_aligned_panel_titles(fig, ax_colors, ax_spectrum, ax_delta_e):
    """Use one figure-level title baseline so panel titles are horizontally aligned."""
    fig.canvas.draw()
    axes = (ax_colors, ax_spectrum, ax_delta_e)
    title_y = max(ax.get_position().y1 for ax in axes) + 0.012
    title_specs = [
        (ax_colors, "(a) Silk Sample Color Matrix", 0.02),
        (ax_spectrum, "(b) Reflectance-Curve Consistency", 0.00),
        (ax_delta_e, "(c) Pairwise ΔE*ab Distribution", 0.00),
    ]
    for ax, title, x_fraction in title_specs:
        bbox = ax.get_position()
        fig.text(
            bbox.x0 + bbox.width * x_fraction,
            title_y,
            format_panel_title(title),
            ha="left",
            va="bottom",
            fontsize=FONT_SIZE_PANEL_TITLE,
            fontweight=FONT_WEIGHT_PANEL_TITLE,
        )


def plot_combined_figure(
    df: pd.DataFrame,
    corrected: pd.DataFrame,
    spectrum_stats: pd.DataFrame,
    delta_e_detail: pd.DataFrame,
    delta_e_stats: pd.DataFrame,
):
    fig = plt.figure(figsize=(FIG_W, FULL_THREE_PANEL_FIG_H), facecolor="white")
    visible_left, visible_right = atlas_visible_x_bounds()
    grid = GridSpec(
        1, 3, figure=fig,
        width_ratios=[0.82, 1.00, 1.28],
        wspace=0.26,
        left=visible_left, right=visible_right,
        top=0.84,
        bottom=FULL_THREE_PANEL_MARGIN_BOTTOM,
    )
    ax_colors = fig.add_subplot(grid[0, 0])
    ax_spectrum = fig.add_subplot(grid[0, 1])
    ax_delta_e = fig.add_subplot(grid[0, 2])
    draw_sample_color_panel(ax_colors, df)
    draw_spectrum_panel(ax_spectrum, corrected, spectrum_stats)
    draw_delta_e_panel(ax_delta_e, delta_e_detail, delta_e_stats)

    for ax in (ax_colors, ax_spectrum, ax_delta_e):
        apply_axis_typography(ax)
        if ax is ax_delta_e:
            apply_fixed_y_label_position(ax, x=-0.08)
        else:
            apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_flexible_panel_box(ax)
        apply_legend_typography(ax, loc=None)

    for ax in (ax_colors, ax_spectrum, ax_delta_e):
        ax.set_title("", loc="center")
        ax.set_title("", loc="left")
    add_aligned_panel_titles(fig, ax_colors, ax_spectrum, ax_delta_e)

    validate_panel_geometry(fig, [(ax, None) for ax in (ax_colors, ax_spectrum, ax_delta_e)])

    save_svg_png(fig, COMBINED_FIG_SVG, COMBINED_FIG_PDF)
    plt.close(fig)


def main():
    print("=" * 60)
    print("绢布基底一致性验证")
    print(f"输入: {INPUT_FILE}")
    print(f"统计输出: {DATA_ANALYSIS_DIR}")
    print(f"图片输出: {DATA_IMAGE_DIR}")
    print("=" * 60)

    df = load_base_table()
    corrected = build_corrected_spectrum(df)
    spectrum_stats = save_spectrum_stats(corrected)

    delta_e_detail, delta_e_stats = compute_pairwise_delta_e(df)
    plot_combined_figure(df, corrected, spectrum_stats, delta_e_detail, delta_e_stats)

    print("生成完成:")
    print(f"  {SPECTRUM_STATS_FILE.name}")
    print(f"  {DELTA_E_DETAIL_FILE.name}")
    print(f"  {DELTA_E_STATS_FILE.name}")
    print(f"  {COMBINED_FIG_SVG.name}")
    print(f"  {COMBINED_FIG_PDF.name}")


if __name__ == "__main__":
    main()
