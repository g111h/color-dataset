# -*- coding: utf-8 -*-
"""
944 样本 · 三类混合 Color Atlas 总览（6 面板）

上排：MM mineral--mineral (28×28) | MN mineral--non-mineral (14×20) | NN non-mineral--non-mineral (20×20) 色块矩阵
下排：380–780 nm 反射率曲线图（该矩阵全部实测 R(λ) 叠加）

MN 矩阵的 mineral 行轴每类仅 2 行（实测为 Cx-3/Cx-4），不再为 Cx-1/Cx-2 留空行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from paper_figure_layout import (
    ATLAS_FIG_H,
    ATLAS_MARGIN_BOTTOM,
    ATLAS_MARGIN_TOP,
    FIG_W,
    MARGIN_LEFT,
    MARGIN_RIGHT,
    PANEL_COL_RATIOS,
    PANEL_HSPACE,
    PANEL_WSPACE,
    add_axes_legend,
    apply_annotation_typography,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
    apply_square_panel_box,
    canonical_full_panel_width_inches,
    FONT_SIZE_LEGEND,
    place_legend_avoiding_content,
    save_svg_png,
    thin_overlapping_ticks,
    validate_english_figure,
    validate_panel_geometry,
)

# ===================== 1. 路径与常量 =====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
RULE_FILE = DATA_DIR / "编号规则.csv"

OUTPUT_STEM = "dataset_mixture_atlas_overview"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_MANIFEST = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_manifest.csv"

N_TABLE_ROWS = 944
VARIANTS_PER_GROUP = 4
MN_MINERAL_VARIANTS = (3, 4)  # MN 中 mineral 行轴实测落在 Cx-3 / Cx-4
LINE_CLASS = dict(color="white", linewidth=1.8)
LINE_VARIANT = dict(color="white", linewidth=0.35)
BORDER_LINE = dict(color="white", linewidth=1.0)

MINERAL_GROUP_RANGE = (1, 7)
NON_MINERAL_GROUP_RANGE = (8, 12)
WL_MIN, WL_MAX = 380, 780
N_WL = WL_MAX - WL_MIN + 1
RFL_Y_MAX = 100.0
SAVE_DPI = 600
EXCLUDED_RGB = np.array([240, 240, 240], dtype=float) / 255.0
PANEL_SIZE_RATIOS = PANEL_COL_RATIOS  # 模板外层三列等宽
ATLAS_ROW_HEIGHT_RATIOS = [0.58, 0.42]  # 上排色块矩阵为视觉核心，下排光谱更紧凑
ATLAS_LOCAL_HSPACE = 0.30  # 字体放大后，上排 x 轴标签与下排标题需要更大行距
ATLAS_LOCAL_BOTTOM = 0.16  # 预留整图底部共享光谱图例
SPECTRUM_P5_P95_COLOR = "#DCE6F0"
SPECTRUM_IQR_COLOR = "#9FBAD1"
SPECTRUM_ALL_CURVE_COLOR = "#355C7D"

PATTERN = re.compile(r"^C(\d+)-(\d+)$", re.IGNORECASE)

PIGMENT_GROUP_NAMES = {
    "C1": "Ochre", "C2": "Cinnabar", "C3": "Realgar", "C4": "Orpiment",
    "C5": "Malachite", "C6": "Azurite", "C7": "Clam white", "C8": "Madder",
    "C9": "Indigo", "C10": "Carbon black", "C11": "Wisteria purple", "C12": "Sap green",
}


@dataclass
class MatrixSpec:
    matrix_type: str
    title: str
    row_variants: list[str]
    col_variants: list[str]
    symmetric: bool
    row_group_range: tuple[int, int]
    col_group_range: tuple[int, int]
    row_variants_per_group: int = VARIANTS_PER_GROUP
    col_variants_per_group: int = VARIANTS_PER_GROUP

    @property
    def n_rows(self) -> int:
        return len(self.row_variants)

    @property
    def n_cols(self) -> int:
        return len(self.col_variants)


# ===================== 2. 工具函数 =====================
def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV 读取失败: {path}")


def load_all_variants() -> list[str]:
    if not RULE_FILE.exists():
        raise FileNotFoundError(f"未找到编号规则表: {RULE_FILE}")
    rules = read_csv_with_encoding(RULE_FILE)
    rules.columns = [str(c).strip() for c in rules.columns]
    code_col = "编号" if "编号" in rules.columns else rules.columns[0]
    codes = [str(row[code_col]).strip() for _, row in rules.iterrows() if str(row[code_col]).strip()]
    if len(codes) != 48:
        raise ValueError(f"编号规则表应有 48 个单色码，实际 {len(codes)} 个")
    return codes


def pigment_group(code: str) -> int:
    match = PATTERN.match(code)
    return int(match.group(1)) if match else 99


def filter_variants(all_variants: list[str], group_lo: int, group_hi: int) -> list[str]:
    return [c for c in all_variants if group_lo <= pigment_group(c) <= group_hi]


def filter_mn_mineral_variants(all_variants: list[str]) -> list[str]:
    """MN mineral 行轴：每类 2 格，对应实测 Cx-3 / Cx-4（不再为 Cx-1/Cx-2 留空）。"""
    variant_set = set(all_variants)
    codes: list[str] = []
    for group in range(MINERAL_GROUP_RANGE[0], MINERAL_GROUP_RANGE[1] + 1):
        for variant in MN_MINERAL_VARIANTS:
            code = f"C{group}-{variant}"
            if code not in variant_set:
                raise ValueError(f"编号规则缺少 MN mineral 行轴所需代码: {code}")
            codes.append(code)
    return codes


def canonical_pair_key(label: str) -> tuple[str, str]:
    label = str(label).strip()
    if "+" not in label:
        return (label, label)
    left, right = label.split("+", 1)
    return tuple(sorted([left.strip(), right.strip()]))


def lab_to_srgb(l: float, a: float, b: float) -> tuple[float, float, float]:
    lab = np.array([l, a, b], dtype=float)
    xyz = colour.Lab_to_XYZ(lab)
    rgb = colour.XYZ_to_sRGB(xyz)
    return tuple(np.clip(rgb, 0.0, 1.0))


def reflectance_columns() -> list[str]:
    return [f"{wl}nm_reflectance" for wl in range(WL_MIN, WL_MAX + 1)]


def build_pair_lookup(df: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    lookup: dict[tuple[str, str], pd.Series] = {}
    for _, row in df.iterrows():
        label = str(row["Sample_ID"]).strip()
        key = canonical_pair_key(label)
        if key not in lookup:
            lookup[key] = row
            continue
        prev_label = str(lookup[key]["Sample_ID"]).strip()
        if "+" in label and "+" not in prev_label:
            lookup[key] = row
    return lookup


def load_training_table() -> tuple[pd.DataFrame, dict[tuple[str, str], pd.Series], list[str]]:
    if not LAB_TABLE.exists():
        raise FileNotFoundError(f"未找到训练总表，请先运行 04_训练总表.py: {LAB_TABLE}")

    raw = read_csv_with_encoding(LAB_TABLE)
    required = {"Label", "L", "a", "b"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"训练总表缺少列: {sorted(missing)}")
    if len(raw) != N_TABLE_ROWS:
        raise ValueError(f"期望 {N_TABLE_ROWS} 行样本，实际 {len(raw)} 行")

    rfl_cols = reflectance_columns()
    missing_rfl = [c for c in rfl_cols if c not in raw.columns]
    if missing_rfl:
        raise ValueError(f"训练总表缺少反射率列（示例）: {missing_rfl[:3]}")

    all_variants = load_all_variants()
    variant_set = set(all_variants)

    table = raw.copy()
    table["Sample_ID"] = table["Label"].astype(str).str.strip()
    table["Lab_L"] = pd.to_numeric(table["L"], errors="coerce")
    table["Lab_a"] = pd.to_numeric(table["a"], errors="coerce")
    table["Lab_b"] = pd.to_numeric(table["b"], errors="coerce")
    if table[["Lab_L", "Lab_a", "Lab_b"]].isna().any().any():
        raise ValueError("存在无法解析的 Lab 值")

    rgb = table.apply(
        lambda row: lab_to_srgb(row["Lab_L"], row["Lab_a"], row["Lab_b"]),
        axis=1,
        result_type="expand",
    )
    table["R"], table["G"], table["B"] = rgb[0], rgb[1], rgb[2]

    pair_lookup = build_pair_lookup(table)

    unknown_codes = set()
    for key in pair_lookup:
        for code in key:
            if code not in variant_set:
                unknown_codes.add(code)
    if unknown_codes:
        raise ValueError(f"训练总表含编号规则中不存在的代码: {sorted(unknown_codes)}")

    return table, pair_lookup, all_variants


def build_matrix_specs(all_variants: list[str]) -> list[MatrixSpec]:
    mineral = filter_variants(all_variants, *MINERAL_GROUP_RANGE)
    non_mineral = filter_variants(all_variants, *NON_MINERAL_GROUP_RANGE)
    mn_mineral = filter_mn_mineral_variants(all_variants)
    if len(mineral) != 28 or len(non_mineral) != 20 or len(mn_mineral) != 14:
        raise ValueError(
            f"变种数量异常: mineral {len(mineral)}、non-mineral {len(non_mineral)}、MN mineral 行 {len(mn_mineral)}"
        )
    return [
        MatrixSpec("MM", "MM: mineral--mineral", mineral, mineral, True, MINERAL_GROUP_RANGE, MINERAL_GROUP_RANGE),
        MatrixSpec(
            "MN", "MN: mineral--non-mineral", mn_mineral, non_mineral, False,
            MINERAL_GROUP_RANGE, NON_MINERAL_GROUP_RANGE,
            row_variants_per_group=2, col_variants_per_group=VARIANTS_PER_GROUP,
        ),
        MatrixSpec("NN", "NN: non-mineral--non-mineral", non_mineral, non_mineral, True, NON_MINERAL_GROUP_RANGE, NON_MINERAL_GROUP_RANGE),
    ]


def iter_matrix_cells(spec: MatrixSpec):
    if spec.symmetric:
        for code_a, code_b in combinations_with_replacement(spec.row_variants, 2):
            yield code_a, code_b
    else:
        for code_a, code_b in product(spec.row_variants, spec.col_variants):
            yield code_a, code_b


def build_manifest(
    spec: MatrixSpec,
    pair_lookup: dict[tuple[str, str], pd.Series],
) -> pd.DataFrame:
    row_idx = {c: i for i, c in enumerate(spec.row_variants)}
    col_idx = {c: i for i, c in enumerate(spec.col_variants)}
    records = []

    for code_a, code_b in iter_matrix_cells(spec):
        key = tuple(sorted([code_a, code_b]))
        idx_a, idx_b = row_idx[code_a], col_idx[code_b]
        if spec.symmetric:
            grid_row, grid_col = idx_a, idx_b
        else:
            grid_row, grid_col = idx_a, idx_b

        base = {
            "Matrix_Type": spec.matrix_type,
            "Code_A": code_a,
            "Code_B": code_b,
            "Pair_Key": f"{key[0]}+{key[1]}" if key[0] != key[1] else key[0],
            "Grid_Row": grid_row,
            "Grid_Col": grid_col,
            "Group_A": pigment_group(code_a),
            "Group_B": pigment_group(code_b),
        }

        if key in pair_lookup:
            sample = pair_lookup[key]
            records.append({
                **base,
                "Status": "measured",
                "Sample_ID": sample["Sample_ID"],
                "Lab_L": sample["Lab_L"],
                "Lab_a": sample["Lab_a"],
                "Lab_b": sample["Lab_b"],
                "R": sample["R"],
                "G": sample["G"],
                "B": sample["B"],
            })
        else:
            records.append({
                **base,
                "Status": "excluded",
                "Sample_ID": "",
                "Lab_L": np.nan,
                "Lab_a": np.nan,
                "Lab_b": np.nan,
                "R": np.nan,
                "G": np.nan,
                "B": np.nan,
            })

    return pd.DataFrame(records)


def build_grids(
    spec: MatrixSpec,
    pair_lookup: dict[tuple[str, str], pd.Series],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rows, n_cols = spec.n_rows, spec.n_cols
    n_wl = WL_MAX - WL_MIN + 1
    rgb_grid = np.tile(EXCLUDED_RGB, (n_rows, n_cols, 1))
    status_grid = np.full((n_rows, n_cols), "excluded", dtype=object)
    spec_grid = np.full((n_rows, n_cols, n_wl), np.nan, dtype=float)

    rfl_cols = reflectance_columns()
    row_idx = {c: i for i, c in enumerate(spec.row_variants)}
    col_idx = {c: i for i, c in enumerate(spec.col_variants)}

    for code_a, code_b in iter_matrix_cells(spec):
        key = tuple(sorted([code_a, code_b]))
        idx_a, idx_b = row_idx[code_a], col_idx[code_b]
        if key not in pair_lookup:
            continue
        sample = pair_lookup[key]
        color = [sample["R"], sample["G"], sample["B"]]
        spectrum = pd.to_numeric(sample[rfl_cols], errors="coerce").to_numpy(dtype=float)

        rgb_grid[idx_a, idx_b] = color
        status_grid[idx_a, idx_b] = "measured"
        spec_grid[idx_a, idx_b] = spectrum

        if spec.symmetric and idx_a != idx_b:
            rgb_grid[idx_b, idx_a] = color
            status_grid[idx_b, idx_a] = "measured"
            spec_grid[idx_b, idx_a] = spectrum

    return rgb_grid, status_grid, spec_grid


def collect_unique_spectra(spec_grid: np.ndarray, spec: MatrixSpec) -> np.ndarray:
    """从矩阵格位提取不重复实测光谱，形状 (n_samples, n_wl)。"""
    spectra: list[np.ndarray] = []
    n = spec.n_rows
    if spec.symmetric:
        for i in range(n):
            for j in range(i, n):
                row = spec_grid[i, j]
                if not np.isnan(row[0]):
                    spectra.append(row)
    else:
        for i in range(spec.n_rows):
            for j in range(spec.n_cols):
                row = spec_grid[i, j]
                if not np.isnan(row[0]):
                    spectra.append(row)
    if not spectra:
        return np.empty((0, N_WL))
    return np.vstack(spectra)


def all_curve_plot_style(n_curves: int) -> dict[str, float | str]:
    """Use thin, low-alpha lines while retaining every measured spectrum."""
    n = max(n_curves, 1)
    return {
        "color": SPECTRUM_ALL_CURVE_COLOR,
        "alpha": float(np.clip(22.0 / n + 0.18, 0.20, 0.30)),
        "linewidth": float(np.clip(1.6 / np.sqrt(n), 0.32, 0.55)),
    }


def group_tick_positions(
    group_lo: int,
    group_hi: int,
    variants_per_group: int = VARIANTS_PER_GROUP,
) -> tuple[list[float], list[str]]:
    positions, labels = [], []
    for group in range(group_lo, group_hi + 1):
        start = (group - group_lo) * variants_per_group
        center = start + variants_per_group / 2
        positions.append(center)
        labels.append(f"C{group}")
    return positions, labels


def draw_matrix_grid_lines(ax, n_rows: int, n_cols: int, row_vpg: int, col_vpg: int):
    for c in range(1, n_cols):
        style = LINE_CLASS if c % col_vpg == 0 else LINE_VARIANT
        ax.plot([c, c], [0, n_rows], **style, solid_capstyle="butt", zorder=3)
    for r in range(1, n_rows):
        style = LINE_CLASS if r % row_vpg == 0 else LINE_VARIANT
        ax.plot([0, n_cols], [r, r], **style, solid_capstyle="butt", zorder=3)
    ax.plot(
        [0, n_cols, n_cols, 0, 0],
        [0, 0, n_rows, n_rows, 0],
        **BORDER_LINE,
        zorder=3,
    )


def spectrum_legend_handles() -> list:
    return [
        Line2D(
            [0], [0],
            color=SPECTRUM_ALL_CURVE_COLOR,
            alpha=0.85,
            linewidth=0.8,
            label="Measured spectra",
        ),
        Patch(
            facecolor=SPECTRUM_P5_P95_COLOR,
            edgecolor="none",
            alpha=0.72,
            label="P5–P95 reflectance range",
        ),
        Patch(
            facecolor=SPECTRUM_IQR_COLOR,
            edgecolor="none",
            alpha=0.78,
            label="P25–P75 interquartile range",
        ),
    ]


def spectrum_line_legend_handles() -> tuple[list, list[str]]:
    handles = spectrum_legend_handles()[:1]
    return handles, [handle.get_label() for handle in handles]


def spectrum_band_legend_handles() -> tuple[list, list[str]]:
    handles = spectrum_legend_handles()[1:]
    return handles, [handle.get_label() for handle in handles]


def plot_spectrum_panel(ax, spec_grid: np.ndarray, spec: MatrixSpec, subtitle: str):
    """横轴 λ、纵轴 R(%)，叠加该矩阵全部实测 R(λ) 曲线。"""
    spectra = collect_unique_spectra(spec_grid, spec)
    wavelengths = np.arange(WL_MIN, WL_MAX + 1, dtype=float)

    ax.set_xlim(WL_MIN, WL_MAX)
    ax.set_xticks(np.arange(WL_MIN, WL_MAX + 1, 80))
    ax.set_ylim(0, RFL_Y_MAX)
    ax.set_facecolor("white")
    ax.grid(True, linestyle="--", linewidth=0.35, alpha=0.45, color="#CCCCCC")

    if len(spectra) == 0:
        note = ax.text(
            0.5, 0.5, "No measured spectra",
            transform=ax.transAxes, ha="center", va="center", color="#888888",
        )
        apply_annotation_typography(note)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance (%)")
        apply_fixed_y_label_position(ax)
        ax.set_title(subtitle, pad=6)
        apply_axis_typography(ax)
        apply_square_panel_box(ax, data_aspect_equal=False)
        return

    p5, p25, _median_curve, p75, p95 = np.nanpercentile(
        spectra, [5, 25, 50, 75, 95], axis=0,
    )
    ax.fill_between(
        wavelengths, p5, p95,
        color=SPECTRUM_P5_P95_COLOR, alpha=0.72, linewidth=0, zorder=1,
    )
    ax.fill_between(
        wavelengths, p25, p75,
        color=SPECTRUM_IQR_COLOR, alpha=0.78, linewidth=0, zorder=2,
    )
    line_style = all_curve_plot_style(len(spectra))
    for curve in spectra:
        ax.plot(
            wavelengths, curve,
            solid_capstyle="round",
            zorder=3,
            **line_style,
        )
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    apply_fixed_y_label_position(ax)
    ax.set_title(f"{subtitle} (n = {len(spectra)} curves)", pad=6)
    apply_axis_typography(ax)
    apply_flexible_panel_box(ax, data_aspect_equal=False)


def plot_color_panel(ax, rgb_grid: np.ndarray, spec: MatrixSpec, subtitle: str):
    n_rows, n_cols = spec.n_rows, spec.n_cols
    ax.imshow(
        rgb_grid,
        origin="upper",
        extent=[0, n_cols, n_rows, 0],
        aspect="auto",
        interpolation="nearest",
        zorder=1,
    )
    draw_matrix_grid_lines(ax, n_rows, n_cols, spec.row_variants_per_group, spec.col_variants_per_group)

    row_pos, row_labels = group_tick_positions(
        *spec.row_group_range, variants_per_group=spec.row_variants_per_group,
    )
    col_pos, col_labels = group_tick_positions(
        *spec.col_group_range, variants_per_group=spec.col_variants_per_group,
    )
    ax.set_yticks(row_pos)
    ax.set_yticklabels(row_labels)
    ax.set_xticks(col_pos)
    ax.set_xticklabels(col_labels)
    ax.tick_params(length=0)
    ax.set_title(subtitle, pad=6)
    if spec.matrix_type == "MM":
        ax.set_ylabel("Mineral A")
    elif spec.matrix_type == "NN":
        ax.set_ylabel("Non-min. A")
    else:
        ax.set_ylabel("Mineral")
    apply_fixed_y_label_position(ax)
    ax.set_xlabel(
        "Mineral B" if spec.matrix_type == "MM" else (
            "Non-min. B" if spec.matrix_type == "NN" else "Non-mineral"
        ),
    )
    apply_axis_typography(ax)
    apply_square_panel_box(ax, data_aspect_equal=False)


def plot_six_panel_figure(
    specs: list[MatrixSpec],
    rgb_grids: list[np.ndarray],
    spec_grids: list[np.ndarray],
    manifests: list[pd.DataFrame],
) -> plt.Figure:
    atlas_fig_h = (
        canonical_full_panel_width_inches()
        * (sum(ATLAS_ROW_HEIGHT_RATIOS) + ATLAS_LOCAL_HSPACE)
        / ((ATLAS_MARGIN_TOP - ATLAS_LOCAL_BOTTOM) * ATLAS_ROW_HEIGHT_RATIOS[0])
    )
    fig = plt.figure(figsize=(FIG_W, atlas_fig_h), facecolor="white")
    gs = GridSpec(
        2, 3,
        figure=fig,
        width_ratios=PANEL_SIZE_RATIOS,
        height_ratios=ATLAS_ROW_HEIGHT_RATIOS,
        hspace=ATLAS_LOCAL_HSPACE,
        wspace=PANEL_WSPACE,
        left=MARGIN_LEFT,
        right=MARGIN_RIGHT,
        top=ATLAS_MARGIN_TOP,
        bottom=ATLAS_LOCAL_BOTTOM,
    )

    top_axes = []
    bottom_axes = []
    top_labels = ("(a)", "(b)", "(c)")
    bottom_labels = ("(d)", "(e)", "(f)")
    for col, (spec, rgb, spec_g, manifest) in enumerate(zip(specs, rgb_grids, spec_grids, manifests)):
        n_meas = int((manifest["Status"] == "measured").sum())
        n_slots = len(manifest)
        color_title = f"{top_labels[col]} {spec.title}\n({spec.n_rows}×{spec.n_cols}, {n_meas}/{n_slots} measured)"
        spec_title = f"{bottom_labels[col]} R(λ) · {spec.matrix_type}"

        ax_top = fig.add_subplot(gs[0, col])
        plot_color_panel(ax_top, rgb, spec, color_title)
        top_axes.append(ax_top)

        ax_bot = fig.add_subplot(gs[1, col])
        plot_spectrum_panel(ax_bot, spec_g, spec, spec_title)
        bottom_axes.append(ax_bot)

    # 模板几何约束：每一排三张主图等高、上下对齐、互不侵入。
    # 此图没有色条，使用 None 占位即可复用公共校验器。
    validate_panel_geometry(fig, [(ax, None) for ax in top_axes])
    validate_panel_geometry(fig, [(ax, None) for ax in bottom_axes])
    for ax in [*top_axes, *bottom_axes]:
        thin_overlapping_ticks(fig, ax)

    fig.canvas.draw()
    line_handles, line_labels = spectrum_line_legend_handles()
    place_legend_avoiding_content(
        bottom_axes[1],
        handles=line_handles,
        labels=line_labels,
        locs=("upper right", "upper left", "lower right", "lower left", "center right", "center left"),
        ncol=1,
    )
    band_handles, band_labels = spectrum_band_legend_handles()
    place_legend_avoiding_content(
        bottom_axes[2],
        handles=band_handles,
        labels=band_labels,
        locs=("lower left", "upper left", "lower right", "upper right", "center left", "center right"),
        ncol=1,
    )

    # 两排必须共享完全相同的三列边界，防止某个面板因标题或标签发生横向漂移。
    for col, (ax_top, ax_bottom) in enumerate(zip(top_axes, bottom_axes), start=1):
        top_box = ax_top.get_position()
        bottom_box = ax_bottom.get_position()
        if not (
            np.isclose(top_box.x0, bottom_box.x0, atol=1e-6)
            and np.isclose(top_box.x1, bottom_box.x1, atol=1e-6)
        ):
            raise ValueError(f"第 {col} 列上下主图未对齐，请检查公共模板布局参数。")

    return fig


def save_figure(fig: plt.Figure):
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF, dpi=SAVE_DPI)
    plt.close(fig)


def export_manifest(all_manifests: list[pd.DataFrame]):
    combined = pd.concat(all_manifests, ignore_index=True)
    combined.to_csv(OUTPUT_MANIFEST, index=False, encoding="utf-8-sig")
    return combined


def print_summary(combined: pd.DataFrame, specs: list[MatrixSpec]):
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"训练总表行数: {N_TABLE_ROWS}")
    for spec in specs:
        sub = combined[combined["Matrix_Type"] == spec.matrix_type]
        measured = sub[sub["Status"] == "measured"]
        print(
            f"\n[{spec.matrix_type}] {spec.title} {spec.n_rows}×{spec.n_cols}: "
            f"measured {len(measured)}/{len(sub)}"
        )
        if len(measured):
            print(
                f"  Lab 范围: L [{measured['Lab_L'].min():.1f}, {measured['Lab_L'].max():.1f}]  "
                f"a [{measured['Lab_a'].min():.1f}, {measured['Lab_a'].max():.1f}]  "
                f"b [{measured['Lab_b'].min():.1f}, {measured['Lab_b'].max():.1f}]"
            )


# ===================== 3. 主程序 =====================
def main():
    _, pair_lookup, all_variants = load_training_table()
    specs = build_matrix_specs(all_variants)

    manifests = []
    rgb_grids = []
    spec_grids = []

    for spec in specs:
        manifest = build_manifest(spec, pair_lookup)
        rgb, _status, spec_g = build_grids(spec, pair_lookup)
        manifests.append(manifest)
        rgb_grids.append(rgb)
        spec_grids.append(spec_g)

    combined = export_manifest(manifests)
    print_summary(combined, specs)

    fig = plot_six_panel_figure(specs, rgb_grids, spec_grids, manifests)
    save_figure(fig)

    print("\n输出文件:")
    print(f"  SVG: {OUTPUT_SVG}")
    print(f"  PDF: {OUTPUT_PDF}")
    print(f"  排序清单: {OUTPUT_MANIFEST}")
    print("处理完成。")


if __name__ == "__main__":
    main()
