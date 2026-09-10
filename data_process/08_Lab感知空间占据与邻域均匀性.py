# -*- coding: utf-8 -*-
"""
Lab 感知空间：CIELAB 占据密度与邻域 ΔE₀₀ 均匀性

数据口径：
  · 来源：data/Lab训练总表.csv（由 04_训练总表.py 从 5nm 光谱计算，等价于 Sampling='5nm'）
  · 去重：self_only 变种去重（Cx-y 与 Cx-y+Cx-y 保留带 '+' 者）
  · 保留全部配方（单色 / 自混 / 跨类混色），去重后约 897 点

输出：
  · data_design/dataset_lab_coverage_spacing_connectivity.svg
  · data_image/dataset_lab_coverage_spacing_connectivity.pdf
    （整栏 3 等宽 bundle：panel+cbar | panel | panel）
  · data_analysis/dataset_lab_coverage_spacing_connectivity_stats.csv
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import binary_fill_holes, binary_propagation
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

from paper_figure_layout import (
    FIG_W,
    add_bundle_title,
    apply_axis_typography,
    apply_colorbar_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
    apply_legend_typography,
    apply_square_panel_box,
    LAB_COMBINED_MARGIN_BOTTOM,
    LAB_COMBINED_MARGIN_TOP,
    lab_combined_fig_height,
    PANEL_CBAR_WIDTH_RATIOS,
    PANEL_CBAR_WSPACE,
    save_svg_png,
    thin_overlapping_ticks,
    validate_english_figure,
    validate_panel_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
OUTPUT_STATS = DATA_ANALYSIS_DIR / "dataset_lab_coverage_spacing_connectivity_stats.csv"
OUTPUT_STEM = "dataset_lab_coverage_spacing_connectivity"
SAMPLING_NOTE = "5nm"
SAVE_DPI = 600
LOCAL_LAYOUT_LEFT = 0.085
LOCAL_LAYOUT_RIGHT = 0.955
LOCAL_PANEL_WSPACE = 0.42
LOCAL_CBAR_WIDTH_RATIOS = [1, 0.085, 0.060, 0.105]
LOCAL_CBAR_WSPACE = 0.08

CODE_PATTERN = re.compile(r"^C(\d+)-(\d+)$", re.IGNORECASE)
KNN_K = 5
CONNECTIVITY_THRESHOLDS = tuple(range(1, 11))
DELTA_E00_THRESHOLD_COLUMN = "ΔE₀₀_threshold"
VOXEL_BINS = 12
KDE_GRID = 220          # 评估网格分辨率
KDE_BW_FACTOR = 1.35    # 相对 Scott 带宽，平滑 KDE
KDE_PAD_INITIAL = 0.10  # KDE 初始边界留白（相对数据跨度）
KDE_PAD_GROWTH = 1.60   # 边界密度过高时逐轮扩展
KDE_PAD_MAX = 0.80      # 防止异常分布无限扩展
CONTOUR_LEVELS = 10     # contourf 填色档数
CONTOUR_PCT_LO = 12     # 密度分位下限（统计裁切；展示层可填洞延拓为最低档）
CONTOUR_PCT_HI = 92     # 密度分位上限
CONTOUR_Z_FLOOR = 0.015 # 参与分位计算的密度底限（相对 zz.max）
CONTOUR_COLOR_GAMMA = 0.55  # PowerNorm：填色区低中档对比
FILL_DISPLAY_HOLES = False  # 关闭支撑域延拓，避免干扰高密度核心区展示

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def make_local_lab_spacing_gridspec(fig: plt.Figure):
    """Create a slightly narrower, wider-spaced layout for the large-font Lab figure."""
    gs_outer = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1, 1, 1],
        wspace=LOCAL_PANEL_WSPACE,
        left=LOCAL_LAYOUT_LEFT,
        right=LOCAL_LAYOUT_RIGHT,
        top=LAB_COMBINED_MARGIN_TOP,
        bottom=LAB_COMBINED_MARGIN_BOTTOM,
    )
    panels = []
    gs_occ = gs_outer[0].subgridspec(
        1,
        4,
        width_ratios=LOCAL_CBAR_WIDTH_RATIOS,
        wspace=LOCAL_CBAR_WSPACE,
    )
    panels.append((fig.add_subplot(gs_occ[0, 0]), fig.add_subplot(gs_occ[0, 2])))
    panels.append((fig.add_subplot(gs_outer[1]), None))
    panels.append((fig.add_subplot(gs_outer[2]), None))
    return gs_outer, panels


@dataclass
class LabSampleSet:
    df: pd.DataFrame
    labs: np.ndarray
    total_rows: int
    dedup_skipped: int


def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV 读取失败: {path}")


def is_self_only_label(label: str) -> bool:
    label = str(label).strip()
    if "+" not in label:
        return CODE_PATTERN.match(label) is not None
    left, right = label.split("+", 1)
    return left.strip().upper() == right.strip().upper()


def self_variant_key(label: str) -> str | None:
    if not is_self_only_label(label):
        return None
    code = label.split("+")[0].strip().upper()
    return code if CODE_PATTERN.match(code) else None


def prefer_self_label(label: str) -> tuple[int, str]:
    label = str(label).strip()
    return (0 if "+" in label else 1, label)


def load_deduped_samples() -> LabSampleSet:
    if not LAB_TABLE.exists():
        raise FileNotFoundError(f"未找到训练总表，请先运行 04_训练总表.py: {LAB_TABLE}")

    raw = read_csv_with_encoding(LAB_TABLE)
    required = {"Label", "L", "a", "b"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"训练总表缺少列: {sorted(missing)}")

    variant_index: dict[str, int] = {}
    rows: list[dict] = []
    dedup_skipped = 0

    for _, row in raw.iterrows():
        label = str(row["Label"]).strip()
        lab = pd.to_numeric(row[["L", "a", "b"]], errors="coerce").to_numpy(dtype=float)
        if np.any(np.isnan(lab)):
            continue

        entry = {
            "Label": label,
            "L": float(lab[0]),
            "a": float(lab[1]),
            "b": float(lab[2]),
        }
        vkey = self_variant_key(label)
        if vkey is not None:
            if vkey in variant_index:
                dedup_skipped += 1
                idx = variant_index[vkey]
                if prefer_self_label(label) < prefer_self_label(rows[idx]["Label"]):
                    rows[idx] = entry
                continue
            variant_index[vkey] = len(rows)

        rows.append(entry)

    df = pd.DataFrame(rows)
    labs = df[["L", "a", "b"]].to_numpy(dtype=float)
    return LabSampleSet(
        df=df,
        labs=labs,
        total_rows=len(raw),
        dedup_skipped=dedup_skipped,
    )


def scientific_blue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "lab_scientific_blue",
        ["#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"],
        N=256,
    )


def compute_voxel_occupancy(labs: np.ndarray, n_bins: int = VOXEL_BINS) -> dict:
    hist, _ = np.histogramdd(labs, bins=[n_bins, n_bins, n_bins])
    occupied = hist[hist > 0]
    total_voxels = n_bins ** 3
    return {
        "grid": f"{n_bins}^3",
        "filled_voxels": int(len(occupied)),
        "total_voxels": total_voxels,
        "empty_fraction": float(1 - len(occupied) / total_voxels),
        "count_mean": float(occupied.mean()),
        "count_std": float(occupied.std()),
        "count_cv": float(occupied.std() / occupied.mean()) if occupied.mean() > 0 else np.nan,
        "count_max": int(occupied.max()),
    }


def compute_knn_de00(labs: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """每点与其 k 个最近邻（CIEDE2000）的平均距离。"""
    n = len(labs)
    if n <= 1:
        return np.zeros(n)

    tree = cKDTree(labs)
    # 在 Lab 欧氏空间多取候选，再精确算 ΔE₀₀
    n_cand = min(n - 1, max(k * 4, k + 8))
    _, cand_idx = tree.query(labs, k=n_cand + 1)
    if n_cand + 1 == 2 and cand_idx.ndim == 1:
        cand_idx = cand_idx.reshape(-1, 2)

    mean_knn = np.zeros(n, dtype=float)
    for i in range(n):
        neighbors = [j for j in cand_idx[i] if j != i][:n_cand]
        dists = [
            float(colour.delta_E(labs[i], labs[j], method="CIE 2000"))
            for j in neighbors
        ]
        dists.sort()
        mean_knn[i] = float(np.mean(dists[:k])) if len(dists) >= k else float(np.mean(dists))
    return mean_knn


def compute_connectivity_curve(
    labs: np.ndarray,
    thresholds: tuple[float, ...] = CONNECTIVITY_THRESHOLDS,
) -> pd.DataFrame:
    """Compute largest connected component ratio under ΔE₀₀ thresholds.

    Each sample is treated as a node.  An undirected edge exists when pairwise
    ΔE₀₀ <= threshold τ.  The returned curve records the fraction of samples in
    the largest connected component for each τ.
    """
    n = len(labs)
    if n == 0:
        raise ValueError("Cannot compute connectivity for an empty Lab sample set.")
    if n == 1:
        return pd.DataFrame({
            DELTA_E00_THRESHOLD_COLUMN: list(thresholds),
            "largest_component_size": [1] * len(thresholds),
            "largest_component_ratio": [1.0] * len(thresholds),
        })

    pair_i: list[np.ndarray] = []
    pair_j: list[np.ndarray] = []
    pair_de: list[np.ndarray] = []
    for i in range(n - 1):
        lab_i = np.repeat(labs[i][None, :], n - i - 1, axis=0)
        lab_j = labs[i + 1:]
        dists = np.asarray(colour.delta_E(lab_i, lab_j, method="CIE 2000"), dtype=float)
        pair_i.append(np.full(n - i - 1, i, dtype=np.int32))
        pair_j.append(np.arange(i + 1, n, dtype=np.int32))
        pair_de.append(dists)

    edges_i = np.concatenate(pair_i)
    edges_j = np.concatenate(pair_j)
    edges_de = np.concatenate(pair_de)
    order = np.argsort(edges_de)
    edges_i = edges_i[order]
    edges_j = edges_j[order]
    edges_de = edges_de[order]

    parent = np.arange(n, dtype=np.int32)
    size = np.ones(n, dtype=np.int32)
    max_size = 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(x: int, y: int) -> None:
        nonlocal max_size
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        if size[rx] < size[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        size[rx] += size[ry]
        max_size = max(max_size, int(size[rx]))

    rows = []
    edge_cursor = 0
    for threshold in sorted(float(t) for t in thresholds):
        while edge_cursor < len(edges_de) and edges_de[edge_cursor] <= threshold:
            union(int(edges_i[edge_cursor]), int(edges_j[edge_cursor]))
            edge_cursor += 1
        rows.append({
            DELTA_E00_THRESHOLD_COLUMN: threshold,
            "largest_component_size": max_size,
            "largest_component_ratio": max_size / n,
        })
    return pd.DataFrame(rows)


def compute_ab_kde_density(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    grid_n: int = KDE_GRID,
    bw_factor: float = KDE_BW_FACTOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """在 a*b* 平面上做二维高斯 KDE，返回网格与密度。"""
    data = np.vstack([a_vals, b_vals])
    kde = gaussian_kde(data, bw_method="scott")
    if bw_factor != 1.0:
        kde.set_bandwidth(kde.factor * bw_factor)
    bw_used = float(kde.factor)

    span_a = max(float(a_vals.max() - a_vals.min()), 1.0)
    span_b = max(float(b_vals.max() - b_vals.min()), 1.0)
    pad_fraction = KDE_PAD_INITIAL

    # KDE 尾部必须在计算网格四周降到展示支撑阈值以下，否则 contourf
    # 会在有限网格边缘形成垂直/水平切口。按需扩展，而不是固定猜一个 padding。
    while True:
        pad_a = max(span_a * pad_fraction, 3.0)
        pad_b = max(span_b * pad_fraction, 3.0)
        a_min, a_max = float(a_vals.min()) - pad_a, float(a_vals.max()) + pad_a
        b_min, b_max = float(b_vals.min()) - pad_b, float(b_vals.max()) + pad_b

        aa, bb = np.mgrid[a_min:a_max:grid_n * 1j, b_min:b_max:grid_n * 1j]
        positions = np.vstack([aa.ravel(), bb.ravel()])
        zz = kde(positions).reshape(aa.shape)

        edge_max = float(max(
            zz[0, :].max(), zz[-1, :].max(),
            zz[:, 0].max(), zz[:, -1].max(),
        ))
        edge_ratio = edge_max / float(zz.max()) if zz.max() > 0 else 0.0
        if edge_ratio <= CONTOUR_Z_FLOOR or pad_fraction >= KDE_PAD_MAX:
            break
        pad_fraction = min(pad_fraction * KDE_PAD_GROWTH, KDE_PAD_MAX)

    return aa, bb, zz, bw_used


def contour_levels_from_density(zz: np.ndarray) -> tuple[np.ndarray, float, float]:
    """分位裁切 + 线性分层；低于 P_lo 不填色，换层级清晰度。"""
    z_floor = float(zz.max()) * CONTOUR_Z_FLOOR
    z_pos = zz.ravel()[zz.ravel() > z_floor]
    if len(z_pos) == 0:
        z_pos = zz.ravel()
    lo, hi = np.percentile(z_pos, [CONTOUR_PCT_LO, CONTOUR_PCT_HI])
    if hi <= lo:
        hi = lo + 1e-12
    return np.linspace(lo, hi, CONTOUR_LEVELS), float(lo), float(hi)


def prepare_display_density(
    zz: np.ndarray,
    level_lo: float,
    fill_holes: bool = FILL_DISPLAY_HOLES,
) -> tuple[np.ndarray, int]:
    """
    展示用 KDE：支撑域（zz > z_floor）内保留连续 zz，支撑域外 nan（白底）。
    低于 P_lo 由 contourf extend='min' 归入最低档，使 level_lo 等值线可平滑绘制。
    """
    z_floor = float(zz.max()) * CONTOUR_Z_FLOOR
    support = zz > z_floor

    if not fill_holes:
        zz_plot = np.where(support, zz, np.nan)
        return zz_plot, 0

    valid = zz >= level_lo
    show = binary_propagation(binary_fill_holes(valid), mask=support)
    filled_cells = int(np.sum(show & support & ~valid))
    zz_plot = np.where(show, zz, np.nan)
    return zz_plot, filled_cells


def save_combined_figure(fig: plt.Figure) -> None:
    """按统一模板保存，并仅压缩上下多余画布。"""
    svg_path = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
    pdf_path = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
    save_svg_png(fig, svg_path, pdf_path, dpi=SAVE_DPI)
    print(f"  已保存: {svg_path}")
    print(f"  已保存: {pdf_path}")


KDE_CBAR_DISPLAY_SCALE = 1e4  # 综合图 colorbar 刻度显示为原始值 ×10⁴，保留精度


def _kde_cbar_tick_scaled(value: float, _pos: int) -> str:
    return f"{value * KDE_CBAR_DISPLAY_SCALE:.2f}"


def style_kde_colorbar(cbar, *, compact: bool = False) -> None:
    """KDE colorbar：总图使用 ×10⁴ 缩放刻度。"""
    if compact:
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(_kde_cbar_tick_scaled))
        cbar.set_label("KDE density (×10$^{-4}$)")
        cbar.ax.yaxis.set_ticks_position("right")
        cbar.ax.tick_params(pad=3, labelleft=False, labelright=True)
    else:
        cbar.set_label("KDE density")
    apply_colorbar_typography(cbar)
    cbar.ax.yaxis.labelpad = 2
    cbar.ax.tick_params(axis="y", pad=4)


def draw_occupancy_on_ax(
    ax: plt.Axes,
    sample_set: LabSampleSet,
    voxel_stats: dict,
    *,
    title_lines: tuple[str, str] | None = None,
    cbar_ax: plt.Axes | None = None,
    cbar_fraction: float = 0.046,
    cbar_pad: float = 0.04,
    square_panel: bool = False,
) -> dict:
    df = sample_set.df
    labs = sample_set.labs
    a_vals = labs[:, 1]
    b_vals = labs[:, 2]

    aa, bb, zz, bw_used = compute_ab_kde_density(a_vals, b_vals)
    levels, level_lo, level_hi = contour_levels_from_density(zz)
    zz_plot, filled_cells = prepare_display_density(zz, level_lo)

    cmap = scientific_blue_cmap()
    norm = PowerNorm(gamma=CONTOUR_COLOR_GAMMA, vmin=level_lo, vmax=level_hi)
    cf = ax.contourf(
        aa, bb, zz_plot,
        levels=levels,
        cmap=cmap,
        norm=norm,
        antialiased=True,
        extend="both",
    )
    ax.contour(
        aa, bb, zz_plot,
        levels=levels,
        colors="#174A7E",
        linewidths=0.55,
        alpha=0.70,
    )

    cbar = (
        ax.figure.colorbar(cf, cax=cbar_ax, extend="both", extendrect=True)
        if cbar_ax is not None
        else ax.figure.colorbar(cf, ax=ax, fraction=cbar_fraction, pad=cbar_pad, extend="both", extendrect=True)
    )
    style_kde_colorbar(cbar, compact=cbar_ax is not None)

    ax.axhline(0, color="#AAAAAA", linewidth=0.8, alpha=0.6, zorder=6)
    ax.axvline(0, color="#AAAAAA", linewidth=0.8, alpha=0.6, zorder=6)
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    apply_fixed_y_label_position(ax)
    if title_lines is None:
        title_lines = (
            "CIELAB coverage density (a*b* KDE)",
            f"Sampling={SAMPLING_NOTE} · deduplicated N={len(df)}",
        )
    ax.set_title(
        f"{title_lines[0]}\n{title_lines[1]}",
        pad=8,
    )
    apply_axis_typography(ax)
    if square_panel:
        apply_square_panel_box(ax, data_aspect_equal=True)
    else:
        apply_flexible_panel_box(ax, data_aspect_equal=True)
    ax.grid(True, linestyle=":", alpha=0.22, color="#BBBBBB")

    return {
        "kde_bandwidth": bw_used,
        "kde_bw_factor": KDE_BW_FACTOR,
        "kde_grid": KDE_GRID,
        "contour_pct_lo": CONTOUR_PCT_LO,
        "contour_pct_hi": CONTOUR_PCT_HI,
        "contour_level_lo": level_lo,
        "contour_level_hi": level_hi,
        "contour_fill_levels": CONTOUR_LEVELS,
        "contour_color_gamma": CONTOUR_COLOR_GAMMA,
        "fill_display_holes": FILL_DISPLAY_HOLES,
        "display_hole_filled_cells": filled_cells,
        "_bw_used": bw_used,
        "_filled_cells": filled_cells,
    }


def draw_knn_hist_on_ax(
    ax: plt.Axes,
    knn_de: np.ndarray,
    *,
    square_panel: bool = False,
) -> tuple[float, float, float, float]:
    p5, p50, p95 = np.percentile(knn_de, [5, 50, 95])
    cv = float(knn_de.std() / knn_de.mean()) if knn_de.mean() > 0 else np.nan

    ax.hist(
        knn_de,
        bins=30,
        color="#5B8FC9",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
    )
    ax.axvline(p50, color="#08519C", linewidth=2, label=f"Median = {p50:.2f}")
    ax.axvline(p5, color="#6BAED6", linestyle="--", linewidth=1.5, label=f"P5 = {p5:.2f}")
    ax.axvline(p95, color="#08306B", linestyle="--", linewidth=1.5, label=f"P95 = {p95:.2f}")
    ax.set_xlabel(rf"Mean k-NN $\Delta E_{{00}}$ (k={KNN_K})")
    ax.set_ylabel("Sample count")
    apply_fixed_y_label_position(ax)
    ax.set_title(r"Neighborhood $\Delta E_{00}$ distribution", pad=8)
    legend = ax.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        framealpha=0.78,
        facecolor="white",
        edgecolor="none",
    )
    apply_axis_typography(ax)
    apply_legend_typography(ax, loc=None)
    if legend is not None:
        legend.set_frame_on(True)
        legend.get_frame().set_facecolor("white")
        legend.get_frame().set_alpha(0.78)
        legend.get_frame().set_edgecolor("none")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    if square_panel:
        apply_square_panel_box(ax, data_aspect_equal=False)
    else:
        apply_flexible_panel_box(ax, data_aspect_equal=False)
    return p5, p50, p95, cv


def draw_connectivity_curve_on_ax(
    ax: plt.Axes,
    connectivity: pd.DataFrame,
    *,
    square_panel: bool = False,
) -> None:
    thresholds = connectivity[DELTA_E00_THRESHOLD_COLUMN].to_numpy(dtype=float)
    ratios = connectivity["largest_component_ratio"].to_numpy(dtype=float)

    ax.plot(
        thresholds,
        ratios,
        color="#08519C",
        marker="o",
        markersize=5.5,
        linewidth=2.2,
        markerfacecolor="#6BAED6",
        markeredgecolor="#08306B",
        zorder=3,
    )
    ax.fill_between(thresholds, ratios, 0, color="#DEEBF7", alpha=0.65, zorder=1)
    if 5 in set(thresholds.astype(int)):
        ratio_at_5 = float(connectivity.loc[
            connectivity[DELTA_E00_THRESHOLD_COLUMN] == 5,
            "largest_component_ratio",
        ].iloc[0])
        ax.axvline(5, color="#08306B", linestyle="--", linewidth=1.2, alpha=0.55, zorder=2)
        ax.scatter(
            [5], [ratio_at_5],
            s=58,
            color="#08306B",
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        ax.annotate(
            f"τ=5: {ratio_at_5 * 100:.1f}%",
            xy=(5, ratio_at_5),
            xytext=(5.25, max(0.08, ratio_at_5 - 0.16)),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=12,
            arrowprops={
                "arrowstyle": "->",
                "color": "#08306B",
                "lw": 1.0,
                "shrinkA": 2,
                "shrinkB": 4,
            },
            color="#08306B",
            zorder=6,
        )
    ax.set_xlabel(r"$\Delta E_{00}$ threshold $\tau$")
    ax.set_ylabel("Largest connected component ratio")
    apply_fixed_y_label_position(ax, x=-0.115)
    ax.set_ylim(0, 1.04)
    ax.set_yticks(np.linspace(0, 1.0, 6))
    ax.set_xticks(thresholds)
    ax.set_title(r"Perceptual connectivity under $\Delta E_{00}$ thresholds", pad=8)
    apply_axis_typography(ax)
    ax.grid(True, linestyle=":", alpha=0.35)
    if square_panel:
        apply_square_panel_box(ax, data_aspect_equal=False)
    else:
        apply_flexible_panel_box(ax, data_aspect_equal=False)


def plot_combined_results(
    sample_set: LabSampleSet,
    voxel_stats: dict,
    knn_de: np.ndarray,
    connectivity: pd.DataFrame,
) -> tuple[dict, dict]:
    """生成唯一整栏总图，并返回 KDE、kNN 与连通性统计。"""
    fig_h = lab_combined_fig_height()
    fig = plt.figure(figsize=(FIG_W, fig_h), facecolor="white")
    gs_outer, panels = make_local_lab_spacing_gridspec(fig)
    (ax_occ, cbar_occ), (ax_hist, _), (ax_conn, _) = panels

    kde_meta = draw_occupancy_on_ax(
        ax_occ,
        sample_set,
        voxel_stats,
        title_lines=("", ""),
        cbar_ax=cbar_occ,
        square_panel=False,
    )
    ax_occ.set_title("")
    ax_occ.set_title("", loc="left")
    p5, p50, p95, cv = draw_knn_hist_on_ax(ax_hist, knn_de, square_panel=False)
    ax_hist.set_title("")
    ax_hist.set_title("", loc="left")

    draw_connectivity_curve_on_ax(ax_conn, connectivity, square_panel=False)
    ax_conn.set_title("")
    ax_conn.set_title("", loc="left")

    # 标题以完整 bundle（主图 + 可选色条）为基准居中，而不是以压缩后的主图居中。
    add_bundle_title(
        fig,
        gs_outer,
        0,
        f"(a) CIELAB Gamut Occupancy\nN={len(sample_set.df)} · Sampling={SAMPLING_NOTE}",
    )
    add_bundle_title(fig, gs_outer, 1, r"(b) Neighborhood $\Delta E_{00}$" "\nDistribution")
    add_bundle_title(fig, gs_outer, 2, r"(c) Connectivity" "\n" r"under $\Delta E_{00}$ thresholds")

    # 模板硬约束：三张主图等高、上下边界一致，色条仅压缩所属主图宽度。
    validate_panel_geometry(fig, panels)
    for ax, _ in panels:
        thin_overlapping_ticks(fig, ax)

    save_combined_figure(fig)
    plt.close(fig)

    kde_stats = {k: v for k, v in kde_meta.items() if not k.startswith("_")}
    knn_stats = {
        "knn_k": KNN_K,
        "knn_de_min": float(knn_de.min()),
        "knn_de_p5": float(p5),
        "knn_de_median": float(p50),
        "knn_de_mean": float(knn_de.mean()),
        "knn_de_p95": float(p95),
        "knn_de_max": float(knn_de.max()),
        "knn_de_cv": cv,
    }
    connectivity_stats = {
        "connectivity_ΔE₀₀_thresholds": "|".join(f"{value:g}" for value in connectivity[DELTA_E00_THRESHOLD_COLUMN]),
        "connectivity_largest_component_ratios": "|".join(
            f"{value:.6f}" for value in connectivity["largest_component_ratio"]
        ),
        "connectivity_ratio_at_ΔE₀₀_1": float(connectivity.loc[connectivity[DELTA_E00_THRESHOLD_COLUMN] == 1, "largest_component_ratio"].iloc[0])
        if (connectivity[DELTA_E00_THRESHOLD_COLUMN] == 1).any() else np.nan,
        "connectivity_ratio_at_ΔE₀₀_5": float(connectivity.loc[connectivity[DELTA_E00_THRESHOLD_COLUMN] == 5, "largest_component_ratio"].iloc[0])
        if (connectivity[DELTA_E00_THRESHOLD_COLUMN] == 5).any() else np.nan,
        "connectivity_ratio_at_ΔE₀₀_10": float(connectivity.loc[connectivity[DELTA_E00_THRESHOLD_COLUMN] == 10, "largest_component_ratio"].iloc[0])
        if (connectivity[DELTA_E00_THRESHOLD_COLUMN] == 10).any() else np.nan,
    }
    return kde_stats, {**knn_stats, **connectivity_stats}


def export_stats(sample_set: LabSampleSet, voxel_stats: dict, knn_stats: dict):
    summary = {
        "source_table": LAB_TABLE.name,
        "sampling": SAMPLING_NOTE,
        "total_rows_raw": sample_set.total_rows,
        "samples_after_dedup": len(sample_set.df),
        "self_variant_dedup_skipped": sample_set.dedup_skipped,
        **{f"voxel_{k}": v for k, v in voxel_stats.items()},
        **knn_stats,
        "L_min": float(sample_set.labs[:, 0].min()),
        "L_max": float(sample_set.labs[:, 0].max()),
        "a_min": float(sample_set.labs[:, 1].min()),
        "a_max": float(sample_set.labs[:, 1].max()),
        "b_min": float(sample_set.labs[:, 2].min()),
        "b_max": float(sample_set.labs[:, 2].max()),
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_STATS, index=False, encoding="utf-8-sig")
    print(f"统计表已保存: {OUTPUT_STATS}")
    return summary


def main():
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"读取: {LAB_TABLE}")
    print(f"口径: Sampling={SAMPLING_NOTE}（Lab训练总表默认）· self_only 变种去重\n")

    sample_set = load_deduped_samples()
    print(
        f"样本: 原始 {sample_set.total_rows} 行 → 去重后 {len(sample_set.df)} 点 "
        f"（跳过重复变种 {sample_set.dedup_skipped}）"
    )

    voxel_stats = compute_voxel_occupancy(sample_set.labs)
    print(
        f"3D 占据: {voxel_stats['filled_voxels']}/{voxel_stats['total_voxels']} 体素 "
        f"(CV={voxel_stats['count_cv']:.3f})"
    )

    print(f"\n计算 k={KNN_K} 近邻 Delta E00 ...")
    knn_de = compute_knn_de00(sample_set.labs, k=KNN_K)

    print(f"计算 Delta E00 阈值连通性曲线: {CONNECTIVITY_THRESHOLDS} ...")
    connectivity = compute_connectivity_curve(sample_set.labs)

    print("\n生成整栏综合图:")
    kde_stats, knn_stats = plot_combined_results(sample_set, voxel_stats, knn_de, connectivity)
    summary = export_stats(sample_set, voxel_stats, {**kde_stats, **knn_stats})

    print("\n" + "=" * 60)
    print(f"kNN Delta E00: median={summary['knn_de_median']:.2f}  "
          f"mean={summary['knn_de_mean']:.2f}  CV={summary['knn_de_cv']:.3f}")
    print(f"Connectivity ratio at Delta E00=10: {summary['connectivity_ratio_at_ΔE₀₀_10']:.3f}")
    print("=" * 60)
    print("处理完成。")


if __name__ == "__main__":
    main()
