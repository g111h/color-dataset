# -*- coding: utf-8 -*-
"""
960 样本 Color Atlas 色块矩阵图（48×48 对称混合矩阵）

功能：
1. 读取 data/Lab训练总表.csv（944 行）与 data/编号规则.csv（48 个单色变种）。
2. 以 48 个单色码为横纵轴，格 (i,j) 表示 variant_i 与 variant_j 的 1:1 混合（A+B=B+A）。
3. 1176 个 canonical 组合中，有实测数据格填色，缺测格留白（QC 剔除或未纳入）。
4. Lab → sRGB 渲染，输出 SVG / PNG / PDF 及设计矩阵清单。

依赖：先运行 04_训练总表.py 生成 Lab训练总表.csv。
"""

from __future__ import annotations

import re
from itertools import combinations_with_replacement
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ===================== 1. 路径配置 =====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"

DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
RULE_FILE = DATA_DIR / "编号规则.csv"

OUTPUT_STEM = "Color_Atlas_960"
OUTPUT_SVG = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.png"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_MANIFEST = DATA_ANALYSIS_DIR / "Color_Atlas_960_排序清单.csv"

GRID_SIZE = 48
N_PIGMENT_GROUPS = 12
VARIANTS_PER_GROUP = 4
N_CANONICAL_SLOTS = GRID_SIZE * (GRID_SIZE + 1) // 2
N_TABLE_ROWS = 944
SAVE_DPI = 600
LAYOUT_METHOD = "mix_matrix_48"

PATTERN = re.compile(r"^C(\d+)-(\d+)$", re.IGNORECASE)

PIGMENT_GROUP_NAMES = {
    "C1": "Ochre", "C2": "Cinnabar", "C3": "Realgar", "C4": "Orpiment",
    "C5": "Malachite", "C6": "Azurite", "C7": "Clam white", "C8": "Madder",
    "C9": "Indigo", "C10": "Carbon black", "C11": "Wisteria purple", "C12": "Sap green",
}


# ===================== 2. 工具函数 =====================
def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV 读取失败: {path}")


def load_variant_axis() -> list[str]:
    """按编号规则表顺序返回 48 个单色码（C1-1 … C12-4）。"""
    if not RULE_FILE.exists():
        raise FileNotFoundError(f"未找到编号规则表: {RULE_FILE}")

    rules = read_csv_with_encoding(RULE_FILE)
    rules.columns = [str(c).strip() for c in rules.columns]
    code_col = "编号" if "编号" in rules.columns else rules.columns[0]

    codes = [str(row[code_col]).strip() for _, row in rules.iterrows() if str(row[code_col]).strip()]
    if len(codes) != GRID_SIZE:
        raise ValueError(f"编号规则表应有 {GRID_SIZE} 个单色码，实际 {len(codes)} 个")
    return codes


def pigment_group(code: str) -> int:
    match = PATTERN.match(code)
    return int(match.group(1)) if match else 99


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


def build_pair_lookup(df: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    """canonical 键 → 样本行；对角线优先保留含 '+' 的自混合行。"""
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


def build_atlas_dataframe() -> tuple[pd.DataFrame, list[str], dict[tuple[str, str], pd.Series]]:
    if not LAB_TABLE.exists():
        raise FileNotFoundError(f"未找到训练总表，请先运行 04_训练总表.py: {LAB_TABLE}")

    raw = read_csv_with_encoding(LAB_TABLE)
    required = {"Label", "L", "a", "b"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"训练总表缺少列: {sorted(missing)}")
    if len(raw) != N_TABLE_ROWS:
        raise ValueError(f"期望 {N_TABLE_ROWS} 行样本，实际 {len(raw)} 行")

    variants = load_variant_axis()
    variant_set = set(variants)
    code_to_idx = {code: idx for idx, code in enumerate(variants)}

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

    records = []
    for code_a, code_b in combinations_with_replacement(variants, 2):
        key = tuple(sorted([code_a, code_b]))
        idx_a, idx_b = code_to_idx[code_a], code_to_idx[code_b]
        row_a_group = pigment_group(code_a)
        row_b_group = pigment_group(code_b)

        if key in pair_lookup:
            sample = pair_lookup[key]
            status = "measured"
            records.append({
                "Layout_Method": LAYOUT_METHOD,
                "Status": status,
                "Code_A": code_a,
                "Code_B": code_b,
                "Pair_Key": f"{key[0]}+{key[1]}" if key[0] != key[1] else key[0],
                "Sample_ID": sample["Sample_ID"],
                "Grid_Row": idx_a,
                "Grid_Col": idx_b,
                "Group_A": row_a_group,
                "Group_B": row_b_group,
                "Lab_L": sample["Lab_L"],
                "Lab_a": sample["Lab_a"],
                "Lab_b": sample["Lab_b"],
                "R": sample["R"],
                "G": sample["G"],
                "B": sample["B"],
            })
        else:
            records.append({
                "Layout_Method": LAYOUT_METHOD,
                "Status": "excluded",
                "Code_A": code_a,
                "Code_B": code_b,
                "Pair_Key": f"{key[0]}+{key[1]}" if key[0] != key[1] else key[0],
                "Sample_ID": "",
                "Grid_Row": idx_a,
                "Grid_Col": idx_b,
                "Group_A": row_a_group,
                "Group_B": row_b_group,
                "Lab_L": np.nan,
                "Lab_a": np.nan,
                "Lab_b": np.nan,
                "R": np.nan,
                "G": np.nan,
                "B": np.nan,
            })

    manifest = pd.DataFrame(records)

    unknown_codes = set()
    for key in pair_lookup:
        for code in key:
            if code not in variant_set:
                unknown_codes.add(code)
    if unknown_codes:
        raise ValueError(f"训练总表含编号规则中不存在的代码: {sorted(unknown_codes)}")

    return manifest, variants, pair_lookup


def build_rgb_grid(
    variants: list[str],
    pair_lookup: dict[tuple[str, str], pd.Series],
) -> tuple[np.ndarray, np.ndarray]:
    rgb_grid = np.ones((GRID_SIZE, GRID_SIZE, 3), dtype=float)
    status_grid = np.full((GRID_SIZE, GRID_SIZE), "excluded", dtype=object)
    code_to_idx = {code: idx for idx, code in enumerate(variants)}

    for key, sample in pair_lookup.items():
        idx_a = code_to_idx[key[0]]
        idx_b = code_to_idx[key[1]]
        color = [sample["R"], sample["G"], sample["B"]]
        rgb_grid[idx_a, idx_b] = color
        rgb_grid[idx_b, idx_a] = color
        status_grid[idx_a, idx_b] = "measured"
        status_grid[idx_b, idx_a] = "measured"

    return rgb_grid, status_grid


def draw_grid_lines(ax):
    for c in range(1, GRID_SIZE):
        width = 0.8 if c % VARIANTS_PER_GROUP == 0 else 0.2
        color = "#666666" if c % VARIANTS_PER_GROUP == 0 else "#FFFFFF"
        ax.plot([c, c], [0, GRID_SIZE], color=color, linewidth=width, zorder=2)
    for r in range(1, GRID_SIZE):
        width = 0.8 if r % VARIANTS_PER_GROUP == 0 else 0.2
        color = "#666666" if r % VARIANTS_PER_GROUP == 0 else "#FFFFFF"
        ax.plot([0, GRID_SIZE], [r, r], color=color, linewidth=width, zorder=2)
    ax.plot(
        [0, GRID_SIZE, GRID_SIZE, 0, 0],
        [0, 0, GRID_SIZE, GRID_SIZE, 0],
        color="#222222",
        linewidth=1.2,
        zorder=2,
    )


def pigment_group_tick_positions() -> tuple[list[float], list[str]]:
    positions = []
    labels = []
    for group in range(1, N_PIGMENT_GROUPS + 1):
        start = (group - 1) * VARIANTS_PER_GROUP
        center = start + VARIANTS_PER_GROUP / 2
        positions.append(center)
        name = PIGMENT_GROUP_NAMES.get(f"C{group}", "")
        labels.append(f"C{group}" if not name else f"C{group}")
    return positions, labels


def plot_atlas(rgb_grid: np.ndarray, manifest: pd.DataFrame):
    cell_size = 0.11
    fig_w = GRID_SIZE * cell_size + 1.2
    fig_h = GRID_SIZE * cell_size + 1.6

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.imshow(
        rgb_grid,
        origin="upper",
        extent=[0, GRID_SIZE, GRID_SIZE, 0],
        interpolation="nearest",
        aspect="equal",
    )
    draw_grid_lines(ax)

    tick_pos, tick_labels = pigment_group_tick_positions()
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_xlabel("Pigment B (C1–C12, 4 variants each)", fontsize=9, labelpad=8)
    ax.set_ylabel("Pigment A (C1–C12, 4 variants each)", fontsize=9, labelpad=8)
    ax.tick_params(length=0)

    n_measured = int((manifest["Status"] == "measured").sum())
    n_excluded = int((manifest["Status"] == "excluded").sum())

    subtitle = (
        f"48×48 symmetric 1:1 mix matrix · {n_measured}/{N_CANONICAL_SLOTS} canonical pairs measured, "
        f"{n_excluded} excluded (D65, 2°)"
    )
    footer = (
        "Cell (i,j): measured CIELAB → sRGB for variant_i + variant_j (order-independent) · "
        "white cells: design slot without accepted measurement"
    )

    fig.suptitle(
        "Color Atlas of 944 Silk-based Pigment Samples",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    ax.set_title(subtitle, fontsize=9, color="#444444", pad=10)

    legend_handles = [
        Patch(facecolor="#888888", edgecolor="#666666", label="Measured mix"),
        Patch(facecolor="white", edgecolor="#AAAAAA", label="Excluded / not in dataset"),
    ]
    legend_handles.extend(
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#666666", markersize=5,
               label=f"C{pid} {PIGMENT_GROUP_NAMES.get(f'C{pid}', '')}")
        for pid in range(1, N_PIGMENT_GROUPS + 1)
    )
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=7,
        frameon=False,
        fontsize=6.5,
        title="Matrix legend",
        title_fontsize=7,
    )

    fig.text(0.5, 0.01, footer, ha="center", fontsize=8, color="#666666")
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    return fig


def save_figure(fig):
    fig.savefig(OUTPUT_SVG, format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PNG, format="png", dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_manifest(manifest: pd.DataFrame):
    manifest.to_csv(OUTPUT_MANIFEST, index=False, encoding="utf-8-sig")


def print_summary(manifest: pd.DataFrame):
    measured = manifest[manifest["Status"] == "measured"]
    excluded = manifest[manifest["Status"] == "excluded"]
    diag = measured[measured["Grid_Row"] == measured["Grid_Col"]]
    off_diag = len(measured) - len(diag)
    symmetric_cells = len(diag) + off_diag * 2

    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"布局方式: {LAYOUT_METHOD} ({GRID_SIZE}×{GRID_SIZE})")
    print(f"训练总表行数: {N_TABLE_ROWS}")
    print(f"canonical 设计格位: {N_CANONICAL_SLOTS}")
    print(f"有实测数据: {len(measured)}")
    print(f"缺测/剔除: {len(excluded)}")
    print(f"矩阵中有色格（对称展开）: {symmetric_cells}")
    print(f"矩阵中留白格（对称展开）: {GRID_SIZE * GRID_SIZE - symmetric_cells}")

    print(f"\nLab 范围（实测）: L [{measured['Lab_L'].min():.1f}, {measured['Lab_L'].max():.1f}]  "
          f"a [{measured['Lab_a'].min():.1f}, {measured['Lab_a'].max():.1f}]  "
          f"b [{measured['Lab_b'].min():.1f}, {measured['Lab_b'].max():.1f}]")

    print("\n各 C 组参与格位（行/列轴，含对角自混合）:")
    for group in range(1, N_PIGMENT_GROUPS + 1):
        cnt = manifest[
            (manifest["Group_A"] == group) | (manifest["Group_B"] == group)
        ]["Status"].eq("measured").sum()
        total = manifest[
            (manifest["Group_A"] == group) | (manifest["Group_B"] == group)
        ].shape[0]
        print(f"  C{group}: {cnt}/{total} measured")


# ===================== 3. 主程序 =====================
def main():
    manifest, variants, pair_lookup = build_atlas_dataframe()
    print_summary(manifest)

    rgb_grid, _status_grid = build_rgb_grid(variants, pair_lookup)
    fig = plot_atlas(rgb_grid, manifest)
    save_figure(fig)
    export_manifest(manifest)

    print("\n输出文件:")
    print(f"  SVG: {OUTPUT_SVG}")
    print(f"  PNG: {OUTPUT_PNG} ({SAVE_DPI} dpi)")
    print(f"  PDF: {OUTPUT_PDF}")
    print(f"  排序清单: {OUTPUT_MANIFEST}")
    print("处理完成。")


if __name__ == "__main__":
    main()
