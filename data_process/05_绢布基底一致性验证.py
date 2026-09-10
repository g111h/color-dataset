# -*- coding: utf-8 -*-
"""
绢布基底一致性验证

功能：
1. 读取 data_analysis/Lab基底总表.csv 中 7 个 silk 基底样本（silk-01 至 silk-07）的 200-800nm 光谱列。
2. 使用 corrected_reflectance = reflectance / baseline * 100 做逐波长 baseline 归一化。
3. 绘制 380-780nm 可见光反射率曲线重叠图：灰线为单个样本，红线为平均曲线。
4. 基于 L*a*b* 计算 7 个样本两两 ΔE₀₀，并绘制箱线散点图。
"""

from itertools import combinations
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from paper_figure_layout import (
    adaptive_scatter_size,
    FONT_SIZE_ANNOTATION,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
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
DELTA_E00_COLUMN = "ΔE₀₀"


def emphasize_individual_spectra_legend(ax: plt.Axes):
    legends = [artist for artist in ax.get_children() if hasattr(artist, "get_texts")]
    for legend in legends:
        texts = [text.get_text() for text in legend.get_texts()]
        handles = getattr(legend, "legend_handles", getattr(legend, "legendHandles", []))
        for text, handle in zip(texts, handles):
            if text == "Individual spectra":
                handle.set_color("#8C8C8C")
                handle.set_alpha(0.55)
                handle.set_linewidth(1.5)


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
    sd_curve = stats["std_corrected_reflectance"].to_numpy(dtype=float)

    for index, (label, curve) in enumerate(zip(labels, values)):
        ax.plot(
            SPECTRUM_WAVELENGTHS,
            curve,
            color="#8C8C8C",
            linewidth=0.8,
            alpha=0.18,
            label="Individual spectra" if index == 0 else "_nolegend_",
        )

    ax.fill_between(
        SPECTRUM_WAVELENGTHS,
        mean_curve - sd_curve,
        mean_curve + sd_curve,
        color="#C92A2A",
        alpha=0.15,
        linewidth=0,
        label="Mean ± SD",
        zorder=8,
    )
    ax.plot(
        SPECTRUM_WAVELENGTHS,
        mean_curve,
        color="#C92A2A",
        linewidth=2.0,
        label="Mean reflectance",
        zorder=10,
    )

    ax.set_title("")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    ax.set_xlim(380, 780)
    ax.set_ylim(40, 100)
    ax.set_yticks(np.arange(40, 101, 10))
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.35)
    place_legend_avoiding_content(ax, split_if_needed=True, framealpha=0.92)
    emphasize_individual_spectra_legend(ax)


def compute_pairwise_delta_e(df: pd.DataFrame):
    lab = df[["L", "a", "b"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    labels = df["Label"].astype(str).tolist()

    rows = []
    for i, j in combinations(range(len(labels)), 2):
        delta_e = float(colour.delta_E(lab[i], lab[j], method="CIE 2000"))
        rows.append({
            "Label_A": labels[i],
            "Label_B": labels[j],
            DELTA_E00_COLUMN: delta_e,
        })

    detail = pd.DataFrame(rows)
    stats = pd.DataFrame([{
        "sample_count": len(labels),
        "pairwise_count": len(detail),
        "mean_ΔE₀₀": detail[DELTA_E00_COLUMN].mean(),
        "std_ΔE₀₀": detail[DELTA_E00_COLUMN].std(ddof=1),
        "median_ΔE₀₀": detail[DELTA_E00_COLUMN].median(),
        "min_ΔE₀₀": detail[DELTA_E00_COLUMN].min(),
        "max_ΔE₀₀": detail[DELTA_E00_COLUMN].max(),
        "all_pairwise_ΔE₀₀_less_than_1": bool((detail[DELTA_E00_COLUMN] < 1.0).all()),
    }])

    detail[DELTA_E00_COLUMN] = detail[DELTA_E00_COLUMN].round(12)
    stats = stats.round(12)
    detail.to_csv(DELTA_E_DETAIL_FILE, index=False, encoding="utf-8-sig")
    stats.to_csv(DELTA_E_STATS_FILE, index=False, encoding="utf-8-sig")
    return detail, stats


def draw_delta_e_panel(ax: plt.Axes, detail: pd.DataFrame, stats: pd.DataFrame):
    values = detail[DELTA_E00_COLUMN].to_numpy(dtype=float)
    mean_delta_e = float(stats.loc[0, "mean_ΔE₀₀"])
    min_delta_e = float(stats.loc[0, "min_ΔE₀₀"])
    max_delta_e = float(stats.loc[0, "max_ΔE₀₀"])
    pairwise_count = int(stats.loc[0, "pairwise_count"])

    ax.boxplot(
        [values],
        positions=[1],
        widths=0.32,
        patch_artist=True,
        showmeans=False,
        boxprops=dict(facecolor="#D7E8F7", edgecolor="#3A6EA5", linewidth=1.6),
        medianprops=dict(color="#1C3D5A", linewidth=2.0),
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

    reference_lines = [
        ("Max", max_delta_e, "#F08C00", "--", 2.0),
        ("Mean", mean_delta_e, "#C92A2A", "--", 2.0),
        ("Min", min_delta_e, "#495057", "--", 1.9),
    ]
    for _name, value, color, linestyle, linewidth in reference_lines:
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
    y_upper = max(1.08, max_delta_e * 1.22)
    ax.set_ylim(0, y_upper)

    annotations = [
        ("Max", max_delta_e, "#F08C00", (1.42, max_delta_e), (0, 4), "right"),
        ("Mean", mean_delta_e, "#C92A2A", (1.42, mean_delta_e), (0, 4), "right"),
        ("Min", min_delta_e, "#495057", (0.58, min_delta_e), (0, 4), "left"),
    ]
    for name, value, color, xy, offset, ha in annotations:
        ax.annotate(
            f"{name} = {value:.4f}",
            xy=xy,
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="bottom",
            fontsize=FONT_SIZE_ANNOTATION,
            color=color,
            zorder=6,
        )
    ax.text(
        0.05,
        0.76,
        f"Pairwise values\n(n={pairwise_count})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_ANNOTATION,
        color="#4D95C7",
        zorder=6,
    )
    ax.set_xticks([1])
    ax.set_xticklabels([""])
    ax.set_xlabel("Silk substrates")
    ax.set_ylabel(r"$\mathbf{\Delta E}_{\mathbf{00}}$")
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)


def plot_combined_figure(
    corrected: pd.DataFrame,
    spectrum_stats: pd.DataFrame,
    delta_e_detail: pd.DataFrame,
    delta_e_stats: pd.DataFrame,
):
    fig = plt.figure(figsize=(16.0, 3.8), facecolor="white")
    grid = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1, 1],
        wspace=0.22,
        top=0.88,
        bottom=0.24,
        left=0.07,
        right=0.98,
    )
    ax_spec = fig.add_subplot(grid[0, 0])
    ax_delta = fig.add_subplot(grid[0, 1])

    draw_spectrum_panel(ax_spec, corrected, spectrum_stats)
    draw_delta_e_panel(ax_delta, delta_e_detail, delta_e_stats)

    panel_titles = {
        ax_spec: "(a) Reflectance Spectrum",
        ax_delta: r"(b) Pairwise $\Delta E_{00}$ Distribution",
    }
    for ax, title in panel_titles.items():
        ax.set_title(format_panel_title(title))

    for ax in (ax_spec, ax_delta):
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_flexible_panel_box(ax)

    validate_panel_geometry(fig, [(ax_spec, None), (ax_delta, None)])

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
    plot_combined_figure(corrected, spectrum_stats, delta_e_detail, delta_e_stats)

    print("生成完成:")
    print(f"  {SPECTRUM_STATS_FILE.name}")
    print(f"  {DELTA_E_DETAIL_FILE.name}")
    print(f"  {DELTA_E_STATS_FILE.name}")
    print(f"  {COMBINED_FIG_SVG.name}")
    print(f"  {COMBINED_FIG_PDF.name}")


if __name__ == "__main__":
    main()
