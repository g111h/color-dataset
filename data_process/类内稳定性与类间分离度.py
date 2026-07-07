# -*- coding: utf-8 -*-
"""
C1–C12 颜料：类内稳定性与类间分离度

两种样本口径：
  · self_only       — 单色 / 自混（论文主表）；同变种 Cx-y 与 Cx-y+Cx-y 去重，仅保留一条
  · all_membership  — 混色样本计入所含各类（附录 sensitivity）

输出：
  · data_analysis/类内稳定性与类间分离度_统计.xlsx（多 sheet）
  · data_image/ 下各口径的 ΔE 箱线图、雨云图、质心距离热图

依赖：先运行 04_训练总表.py 生成 Lab训练总表.csv。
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
from scipy.signal import savgol_filter
from scipy.stats import gaussian_kde

from paper_figure_layout import (
    add_half_width_colorbar,
    adaptive_scatter_size,
    apply_annotation_typography,
    apply_axis_typography,
    apply_colorbar_typography,
    apply_fixed_y_label_position,
    dense_grid_annotation_size,
    finalize_half_width_axis,
    make_half_width_figure,
    save_svg_png,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"

DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
RULE_FILE = DATA_DIR / "编号规则.csv"
OUTPUT_EXCEL = DATA_ANALYSIS_DIR / "类内稳定性与类间分离度_统计.xlsx"
HEATMAP_VMAX_PERCENTILE = 92  # 质心热图色标上限（分位数 cap，格内仍标注真实 ΔE）
HEATMAP_COLOR_GAMMA = 0.42    # <1 拉伸低 ΔE 区色阶对比（PowerNorm）

STANDARD_WL = np.arange(380, 701, 1)
SPECTRUM_COLS = [f"{wl}nm_reflectance" for wl in STANDARD_WL]

SAMPLE_MODES = ("self_only", "all_membership")
MODE_LABELS = {
    "self_only": "Self-only (mono / self-mix, de-duplicated per variant)",
    "all_membership": "All membership (mixed samples counted per class)",
}
MODE_SHORT_LABELS = {
    "self_only": "Self-only",
    "all_membership": "All membership",
}

PIGMENT_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#FACF1E",
    "C5": "#23A782", "C6": "#1D4FE2", "C7": "#FFEFE1", "C8": "#CB3A56",
    "C9": "#2F5582", "C10": "#211815", "C11": "#9662A2", "C12": "#A2CE92",
}
PIGMENT_EDGE = {"C7": "#AAAAAA"}

CODE_PATTERN = re.compile(r"^C(\d+)-(\d+)$", re.IGNORECASE)
GROUP_PATTERN = re.compile(r"^(C\d+)-", re.IGNORECASE)


@dataclass
class AnalysisResult:
    mode: str
    groups: list[str]
    stats: dict
    var_data: list[list[float]]
    de_data: list[list[float]]
    centroids: dict[str, np.ndarray]
    inter_de: pd.DataFrame
    summary: dict[str, float | int | str]
    skipped: int
    dedup_skipped: int
    total_rows: int
    assignment_count: int


def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV 读取失败: {path}")


def load_pigment_names() -> dict[str, str]:
    if not RULE_FILE.exists():
        return {}
    df = read_csv_with_encoding(RULE_FILE)
    df.columns = [str(c).strip() for c in df.columns]
    code_col = "编号" if "编号" in df.columns else df.columns[0]
    name_col = next((c for c in df.columns if "颜料" in c and "名" in c), None)
    if name_col is None:
        name_col = "颜料名称" if "颜料名称" in df.columns else None
    if name_col is None:
        return {}

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        m = GROUP_PATTERN.match(str(row[code_col]).strip())
        if m:
            grp = m.group(1).upper()
            if grp not in mapping:
                mapping[grp] = str(row[name_col]).strip()
    return mapping


def sort_groups(groups: list[str]) -> list[str]:
    return sorted(groups, key=lambda g: int(re.search(r"\d+", g).group()))


def is_self_only_label(label: str) -> bool:
    label = str(label).strip()
    if "+" not in label:
        return CODE_PATTERN.match(label) is not None
    left, right = label.split("+", 1)
    return left.strip().upper() == right.strip().upper()


def self_variant_key(label: str) -> str | None:
    """将 Cx-y 与 Cx-y+Cx-y 映射为同一变种键。"""
    if not is_self_only_label(label):
        return None
    code = label.split("+")[0].strip().upper()
    return code if CODE_PATTERN.match(code) else None


def prefer_self_label(label: str) -> tuple[int, str]:
    """优先保留带 '+' 的自混 Label（与 Atlas canonical 一致）。"""
    label = str(label).strip()
    return (0 if "+" in label else 1, label)


def extract_groups(label: str, mode: str) -> list[str]:
    label = str(label).strip()
    if mode == "self_only":
        if not is_self_only_label(label):
            return []
        part = label.split("+")[0].strip()
        m = GROUP_PATTERN.match(part)
        return [m.group(1).upper()] if m else []

    groups: list[str] = []
    for part in label.split("+"):
        m = GROUP_PATTERN.match(part.strip())
        if m:
            grp = m.group(1).upper()
            if grp not in groups:
                groups.append(grp)
    return groups


def smooth_spectrum(ref: np.ndarray, window_length: int = 7, polyorder: int = 2) -> np.ndarray:
    if len(ref) <= window_length:
        return ref
    if window_length % 2 == 0:
        window_length += 1
    try:
        return np.clip(savgol_filter(ref, window_length, polyorder), 0, None)
    except Exception:
        return ref


def load_group_data(mode: str) -> tuple[dict, int, int, int]:
    if not LAB_TABLE.exists():
        raise FileNotFoundError(f"未找到训练总表，请先运行 04_训练总表.py: {LAB_TABLE}")

    df = read_csv_with_encoding(LAB_TABLE)
    required = {"Label", "L", "a", "b"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"训练总表缺少列: {sorted(missing)}")
    missing_spectrum = [c for c in SPECTRUM_COLS if c not in df.columns]
    if missing_spectrum:
        raise ValueError(f"训练总表缺少反射率列，例如: {missing_spectrum[0]}")

    group_data: dict[str, dict] = {}
    skipped = 0
    dedup_skipped = 0

    for _, row in df.iterrows():
        label = str(row["Label"]).strip()
        groups = extract_groups(label, mode)
        if not groups:
            skipped += 1
            continue

        spectrum = pd.to_numeric(row[SPECTRUM_COLS], errors="coerce").to_numpy(dtype=float)
        lab = pd.to_numeric(row[["L", "a", "b"]], errors="coerce").to_numpy(dtype=float)
        if np.any(np.isnan(spectrum)) or np.any(np.isnan(lab)):
            skipped += 1
            continue

        spectrum = smooth_spectrum(spectrum)
        for grp in groups:
            bucket = group_data.setdefault(
                grp,
                {"spectra": [], "labs": [], "labels": [], "variant_index": {}},
            )

            if mode == "self_only":
                vkey = self_variant_key(label)
                if vkey is None:
                    continue
                if vkey in bucket["variant_index"]:
                    dedup_skipped += 1
                    idx = bucket["variant_index"][vkey]
                    if prefer_self_label(label) < prefer_self_label(bucket["labels"][idx]):
                        bucket["spectra"][idx] = spectrum
                        bucket["labs"][idx] = lab
                        bucket["labels"][idx] = label
                    continue
                bucket["variant_index"][vkey] = len(bucket["spectra"])

            bucket["spectra"].append(spectrum)
            bucket["labs"].append(lab)
            bucket["labels"].append(label)

    for bucket in group_data.values():
        bucket.pop("variant_index", None)

    return group_data, skipped, dedup_skipped, len(df)


def intra_group_spectral_var(spectra: list[np.ndarray]) -> list[float]:
    if len(spectra) < 2:
        return [0.0] * max(len(spectra), 1)
    arr = np.array(spectra)
    mean = arr.mean(axis=0)
    return [float(np.mean((s - mean) ** 2)) for s in arr]


def intra_group_delta_e(labs: list[np.ndarray]) -> list[float]:
    if len(labs) < 2:
        return [0.0] * max(len(labs), 1)
    arr = np.array(labs)
    mean_lab = arr.mean(axis=0)
    return [float(colour.delta_E(lab, mean_lab, method="CIE 1976")) for lab in arr]


def compute_centroids(group_data: dict, groups: list[str]) -> dict[str, np.ndarray]:
    return {g: np.mean(np.array(group_data[g]["labs"]), axis=0) for g in groups}


def compute_inter_de_matrix(centroids: dict[str, np.ndarray], groups: list[str]) -> pd.DataFrame:
    matrix = np.zeros((len(groups), len(groups)), dtype=float)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            if i == j:
                matrix[i, j] = 0.0
            else:
                matrix[i, j] = float(colour.delta_E(centroids[gi], centroids[gj], method="CIE 1976"))
    return pd.DataFrame(matrix, index=groups, columns=groups)


def compute_summary(stats: dict, groups: list[str], inter_de: pd.DataFrame) -> dict:
    off_diag = inter_de.values[~np.eye(len(groups), dtype=bool)]
    max_intra = max(stats[g]["de_max"] for g in groups)
    p95_intra = max(stats[g]["de_p95"] for g in groups)
    min_centroid = float(np.min(off_diag)) if len(off_diag) else 0.0
    mean_centroid = float(np.mean(off_diag)) if len(off_diag) else 0.0
    max_centroid = float(np.max(off_diag)) if len(off_diag) else 0.0
    return {
        "n_groups": len(groups),
        "min_centroid_de": round(min_centroid, 3),
        "mean_centroid_de": round(mean_centroid, 3),
        "max_centroid_de": round(max_centroid, 3),
        "max_intra_de": round(max_intra, 3),
        "max_intra_de_p95": round(p95_intra, 3),
        "separation_ratio_max": round(min_centroid / max_intra, 3) if max_intra > 0 else np.nan,
        "separation_ratio_p95": round(min_centroid / p95_intra, 3) if p95_intra > 0 else np.nan,
    }


def analyze_mode(mode: str, pigment_names: dict[str, str]) -> AnalysisResult:
    group_data, skipped, dedup_skipped, total_rows = load_group_data(mode)
    if not group_data:
        raise RuntimeError(f"模式 {mode} 无可用数据")

    groups = sort_groups(list(group_data.keys()))
    stats: dict = {}
    var_data: list[list[float]] = []
    de_data: list[list[float]] = []

    for grp in groups:
        spectra = group_data[grp]["spectra"]
        labs = group_data[grp]["labs"]
        lab_arr = np.array(labs)
        var_vals = intra_group_spectral_var(spectra)
        de_vals = intra_group_delta_e(labs)
        var_data.append(var_vals)
        de_data.append(de_vals)

        stats[grp] = {
            "n": len(spectra),
            "name": pigment_names.get(grp, grp),
            "L_mean": float(lab_arr[:, 0].mean()),
            "L_sd": float(lab_arr[:, 0].std(ddof=1)) if len(lab_arr) > 1 else 0.0,
            "a_mean": float(lab_arr[:, 1].mean()),
            "a_sd": float(lab_arr[:, 1].std(ddof=1)) if len(lab_arr) > 1 else 0.0,
            "b_mean": float(lab_arr[:, 2].mean()),
            "b_sd": float(lab_arr[:, 2].std(ddof=1)) if len(lab_arr) > 1 else 0.0,
            "var_mean": float(np.mean(var_vals)),
            "var_std": float(np.std(var_vals, ddof=1)) if len(var_vals) > 1 else 0.0,
            "var_median": float(np.median(var_vals)),
            "de_mean": float(np.mean(de_vals)),
            "de_std": float(np.std(de_vals, ddof=1)) if len(de_vals) > 1 else 0.0,
            "de_median": float(np.median(de_vals)),
            "de_p95": float(np.percentile(de_vals, 95)),
            "de_max": float(np.max(de_vals)),
        }

    centroids = compute_centroids(group_data, groups)
    inter_de = compute_inter_de_matrix(centroids, groups)
    summary = compute_summary(stats, groups, inter_de)
    summary["mode"] = mode
    summary["mode_label"] = MODE_LABELS[mode]
    summary["assignment_count"] = sum(stats[g]["n"] for g in groups)
    summary["dedup_skipped"] = dedup_skipped

    return AnalysisResult(
        mode=mode,
        groups=groups,
        stats=stats,
        var_data=var_data,
        de_data=de_data,
        centroids=centroids,
        inter_de=inter_de,
        summary=summary,
        skipped=skipped,
        dedup_skipped=dedup_skipped,
        total_rows=total_rows,
        assignment_count=int(summary["assignment_count"]),
    )


def intra_table_rows(result: AnalysisResult) -> list[dict]:
    rows = []
    for grp in result.groups:
        s = result.stats[grp]
        rows.append({
            "Group": grp,
            "Pigment": s["name"],
            "N": s["n"],
            "L_mean": round(s["L_mean"], 3),
            "L_SD": round(s["L_sd"], 3),
            "a_mean": round(s["a_mean"], 3),
            "a_SD": round(s["a_sd"], 3),
            "b_mean": round(s["b_mean"], 3),
            "b_SD": round(s["b_sd"], 3),
            "Spectral_MSE_mean": round(s["var_mean"], 5),
            "Spectral_MSE_SD": round(s["var_std"], 5),
            "Spectral_MSE_median": round(s["var_median"], 5),
            "DE_mean": round(s["de_mean"], 3),
            "DE_SD": round(s["de_std"], 3),
            "DE_median": round(s["de_median"], 3),
            "DE_p95": round(s["de_p95"], 3),
            "DE_max": round(s["de_max"], 3),
        })
    return rows


def centroid_table_rows(result: AnalysisResult) -> list[dict]:
    rows = []
    for grp in result.groups:
        c = result.centroids[grp]
        rows.append({
            "Group": grp,
            "Pigment": result.stats[grp]["name"],
            "Centroid_L": round(float(c[0]), 3),
            "Centroid_a": round(float(c[1]), 3),
            "Centroid_b": round(float(c[2]), 3),
        })
    return rows


def export_excel(results: dict[str, AnalysisResult]):
    def write_to(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for mode in SAMPLE_MODES:
                r = results[mode]
                prefix = "SelfOnly" if mode == "self_only" else "AllMembership"
                pd.DataFrame(intra_table_rows(r)).to_excel(
                    writer, sheet_name=f"{prefix}_Intra", index=False,
                )
                pd.DataFrame(centroid_table_rows(r)).to_excel(
                    writer, sheet_name=f"{prefix}_Centroids", index=False,
                )
                r.inter_de.to_excel(writer, sheet_name=f"{prefix}_InterDE")
                pd.DataFrame([r.summary]).to_excel(
                    writer, sheet_name=f"{prefix}_Summary", index=False,
                )

    try:
        write_to(OUTPUT_EXCEL)
        output_path = OUTPUT_EXCEL
    except PermissionError:
        output_path = OUTPUT_EXCEL.with_name(f"{OUTPUT_EXCEL.stem}_更新版.xlsx")
        print(f"原统计表被占用，改写到: {output_path}")
        write_to(output_path)
    print(f"统计表已保存: {output_path}")


def _boxplot_kwargs():
    return dict(
        patch_artist=True,
        notch=False,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2, color="#444444"),
        capprops=dict(linewidth=1.2, color="#444444"),
        flierprops=dict(marker="o", markersize=4, alpha=0.5, markerfacecolor="red"),
        widths=0.6,
    )


def _color_boxes(bp, groups: list[str]):
    for patch, grp in zip(bp["boxes"], groups):
        patch.set_facecolor(PIGMENT_COLORS.get(grp, "#888888"))
        patch.set_alpha(0.85)
        patch.set_edgecolor(PIGMENT_EDGE.get(grp, "black"))
        patch.set_linewidth(1.2)


def plot_de_boxplot(result: AnalysisResult):
    groups = result.groups
    x_pos = np.arange(len(groups))
    fig, ax = make_half_width_figure()
    bp = ax.boxplot(result.de_data, positions=x_pos, tick_labels=groups, **_boxplot_kwargs())
    _color_boxes(bp, groups)
    ax.set_ylabel("ΔE*ab to class centroid")
    ax.set_xlabel("Pigment group")
    ax.set_title(f"Intra-Class ΔE*ab\n({MODE_SHORT_LABELS[result.mode]})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)
    finalize_half_width_axis(fig, ax)
    svg_path = DATA_IMAGE_DIR / f"类内稳定性_{result.mode}_ΔE箱线图.svg"
    png_path = DATA_IMAGE_DIR / f"类内稳定性_{result.mode}_ΔE箱线图.png"
    save_svg_png(fig, svg_path, png_path)
    plt.close(fig)
    print(f"  箱线图: {svg_path}, {png_path}")


def _half_violin(ax, values: np.ndarray, position: float, width: float = 0.35, color: str = "#888888"):
    if len(values) < 2 or np.std(values) < 1e-9:
        return
    kde = gaussian_kde(values)
    y_grid = np.linspace(values.min(), values.max(), 80)
    density = kde(y_grid)
    density = density / density.max() * width
    ax.fill_betweenx(y_grid, position, position + density, color=color, alpha=0.35, linewidth=0)
    ax.plot(position + density, y_grid, color=color, alpha=0.6, linewidth=0.8)


def plot_de_raincloud(result: AnalysisResult):
    groups = result.groups
    rng = np.random.default_rng(42)
    fig, ax = make_half_width_figure()
    point_size = adaptive_scatter_size(fig, ax, max(result.assignment_count, 1))

    for i, (grp, vals) in enumerate(zip(groups, result.de_data)):
        color = PIGMENT_COLORS.get(grp, "#888888")
        arr = np.asarray(vals, dtype=float)
        _half_violin(ax, arr, i - 0.22, width=0.28, color=color)
        ax.boxplot(
            [arr], positions=[i], widths=0.12,
            patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.75, edgecolor=PIGMENT_EDGE.get(grp, "black")),
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(linewidth=1.0, color="#444444"),
            capprops=dict(linewidth=1.0, color="#444444"),
            flierprops=dict(marker="none"),
        )
        jitter_x = rng.normal(i + 0.18, 0.035, size=len(arr))
        ax.scatter(jitter_x, arr, s=point_size, c=color, alpha=0.55, edgecolors="none", zorder=3)

    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("ΔE*ab to class centroid")
    ax.set_xlabel("Pigment group")
    ax.set_title(f"Intra-Class Raincloud\n({MODE_SHORT_LABELS[result.mode]})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(bottom=0)
    finalize_half_width_axis(fig, ax)
    svg_path = DATA_IMAGE_DIR / f"类内稳定性_{result.mode}_ΔE雨云图.svg"
    png_path = DATA_IMAGE_DIR / f"类内稳定性_{result.mode}_ΔE雨云图.png"
    save_svg_png(fig, svg_path, png_path)
    plt.close(fig)
    print(f"  雨云图: {svg_path}, {png_path}")


def centroid_heatmap_cmap() -> LinearSegmentedColormap:
    """白→灰→黑；低 ΔE 段灰阶更密，便于区分相近质心距。"""
    return LinearSegmentedColormap.from_list(
        "centroid_de_gray",
        [
            "#FFFFFF", "#F2F2F2", "#E6E6E6", "#D9D9D9",
            "#CCCCCC", "#B3B3B3", "#999999", "#808080",
            "#666666", "#4D4D4D", "#333333", "#1A1A1A", "#000000",
        ],
        N=256,
    )


def plot_centroid_heatmap(result: AnalysisResult):
    groups = result.groups
    matrix = result.inter_de.values
    n = len(groups)
    off_diag = matrix[~np.eye(n, dtype=bool)] if n > 1 else np.array([1.0])
    vmax_true = float(np.max(off_diag)) if len(off_diag) else 1.0
    vmax_cap = float(np.percentile(off_diag, HEATMAP_VMAX_PERCENTILE)) if len(off_diag) else vmax_true
    if vmax_cap <= 0:
        vmax_cap = vmax_true

    fig, ax = make_half_width_figure()
    cmap = centroid_heatmap_cmap()
    norm = PowerNorm(gamma=HEATMAP_COLOR_GAMMA, vmin=0, vmax=vmax_cap)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(groups)
    ax.set_yticklabels(groups)
    ax.set_xlabel("Class centroid (column)")
    ax.set_ylabel("Class centroid (row)")
    ax.set_title(f"Inter-Class Centroid ΔE*ab\n({MODE_SHORT_LABELS[result.mode]})", pad=8)

    for i in range(n):
        for j in range(n):
            val = float(matrix[i, j])
            if i == j:
                text = "0"
            elif val > vmax_cap:
                text = f"{val:.1f}*"
            else:
                text = f"{val:.1f}"
            display_val = min(val, vmax_cap)
            norm_level = float(norm(display_val)) if display_val > 0 else 0.0
            color = "white" if norm_level > 0.50 else "black"
            annotation = ax.text(j, i, text, ha="center", va="center", color=color)
            apply_annotation_typography(annotation)
            annotation.set_fontsize(dense_grid_annotation_size(n))

    cbar = add_half_width_colorbar(fig, ax, im)
    cbar.set_label(
        f"ΔE*ab (0–{vmax_cap:.0f}, γ={HEATMAP_COLOR_GAMMA}; > cap saturated)",
    )
    apply_colorbar_typography(cbar)
    apply_axis_typography(ax)
    apply_fixed_y_label_position(ax)
    svg_path = DATA_IMAGE_DIR / f"类间分离_{result.mode}_质心距离热图.svg"
    png_path = DATA_IMAGE_DIR / f"类间分离_{result.mode}_质心距离热图.png"
    save_svg_png(fig, svg_path, png_path)
    plt.close(fig)
    print(f"  质心热图: {svg_path}, {png_path} (cap P{HEATMAP_VMAX_PERCENTILE}={vmax_cap:.1f}, max={vmax_true:.1f})")


def print_report(result: AnalysisResult):
    print(f"\n{'=' * 92}")
    print(f"模式: {MODE_LABELS[result.mode]} ({result.mode})")
    print(f"{'=' * 92}")
    print(
        f"{'类别':<6} {'颜料':<10} {'N':>4} "
        f"{'ΔE mean±SD':>14} {'ΔE p95':>8} {'ΔE max':>8} {'MSE mean':>10}"
    )
    print("-" * 92)
    for grp in result.groups:
        s = result.stats[grp]
        print(
            f"{grp:<6} {s['name']:<10} {s['n']:>4} "
            f"{s['de_mean']:.3f}±{s['de_std']:.3f} "
            f"{s['de_p95']:>8.3f} {s['de_max']:>8.3f} {s['var_mean']:>10.5f}"
        )
    sm = result.summary
    print("-" * 92)
    print(
        f" 总表行数: {result.total_rows} | 跳过: {result.skipped} | "
        f"单色/自混去重: {result.dedup_skipped} | 分组计数: {result.assignment_count}"
    )
    print(
        f" 类间质心 ΔE: min={sm['min_centroid_de']} mean={sm['mean_centroid_de']} max={sm['max_centroid_de']}"
    )
    print(
        f" 类内最大 ΔE: {sm['max_intra_de']} | 类内 p95 最大: {sm['max_intra_de_p95']}"
    )
    print(
        f" 分离比 (min centroid ΔE / max intra ΔE): {sm['separation_ratio_max']} | "
        f"(vs p95): {sm['separation_ratio_p95']}"
    )
    print(f"{'=' * 92}")


def main():
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"读取: {LAB_TABLE}")

    pigment_names = load_pigment_names()
    results: dict[str, AnalysisResult] = {}

    for mode in SAMPLE_MODES:
        results[mode] = analyze_mode(mode, pigment_names)
        print_report(results[mode])

    export_excel(results)

    print("\n生成图表:")
    for mode in SAMPLE_MODES:
        print(f" [{mode}]")
        plot_de_boxplot(results[mode])
        plot_de_raincloud(results[mode])
        plot_centroid_heatmap(results[mode])

    print("\n处理完成。")
    print("论文主表 → Excel SelfOnly_* sheets + self_only 图")
    print("附录 sensitivity → Excel AllMembership_* sheets + all_membership 图")


if __name__ == "__main__":
    main()
