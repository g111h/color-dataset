# -*- coding: utf-8 -*-
"""
12 类颜料组内一致性分析

功能：
1. 读取 data/Lab训练总表.csv（由 04_训练总表.py 生成）。
2. 按 C1-C12 分组，计算组内光谱 MSE 与 CIE 1976 ΔE*ab。
3. 输出统计表与 2×2 箱线图/误差棒图。

依赖：先运行 04_训练总表.py 生成 Lab训练总表.csv。
"""

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ===================== 1. 路径配置 =====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
RULE_FILE = DATA_DIR / "编号规则.csv"

OUTPUT_EXCEL = DATA_ANALYSIS_DIR / "各颜料类别的详细统计.xlsx"
OUTPUT_FIG = DATA_ANALYSIS_DIR / "箱线图_误差棒图.svg"

STANDARD_WL = np.arange(380, 701, 1)
SPECTRUM_COLS = [f"{wl}nm_reflectance" for wl in STANDARD_WL]

PIGMENT_COLORS = {
    "C1":  "#845A33",
    "C2":  "#BD1E15",
    "C3":  "#F36B1D",
    "C4":  "#FACF1E",
    "C5":  "#23A782",
    "C6":  "#1D4FE2",
    "C7":  "#FFEFE1",
    "C8":  "#CB3A56",
    "C9":  "#2F5582",
    "C10": "#211815",
    "C11": "#9662A2",
    "C12": "#A2CE92",
}
PIGMENT_EDGE = {"C7": "#AAAAAA"}


# ===================== 2. 数据读取 =====================
def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"CSV 读取失败: {path}")


def load_pigment_names() -> dict[str, str]:
    """从编号规则表建立 C1-C12 -> 颜料名称 映射。"""
    if not RULE_FILE.exists():
        print(f"警告: 未找到编号规则表 {RULE_FILE}")
        return {}

    df = read_csv_with_encoding(RULE_FILE)
    df.columns = [str(c).strip() for c in df.columns]

    code_col = "编号" if "编号" in df.columns else df.columns[0]
    name_col = "颜料名称" if "颜料名称" in df.columns else None
    if name_col is None:
        for col in df.columns:
            if "颜料" in col and "名" in col:
                name_col = col
                break
    if name_col is None:
        return {}

    mapping = {}
    for _, row in df.iterrows():
        m = re.match(r"^(C\d+)-", str(row[code_col]).strip(), re.IGNORECASE)
        if m:
            grp = m.group(1).upper()
            if grp not in mapping:
                mapping[grp] = str(row[name_col]).strip()
    return mapping


def extract_pigment_groups(label: str) -> list[str]:
    """从样本 Label 提取颜料类别，混合样本如 C1-1+C2-3 会归入多个组。"""
    groups = []
    for part in label.split("+"):
        m = re.match(r"^(C\d+)-", part.strip(), re.IGNORECASE)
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


def load_group_data() -> tuple[dict, int, int]:
    """
    读取训练总表并按颜料类别分组。

    返回:
        group_data: {C1: {"spectra": [...], "labs": [...]}, ...}
        skipped: 跳过的行数
        total_rows: 总行数
    """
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

    for _, row in df.iterrows():
        label = str(row["Label"]).strip()
        groups = extract_pigment_groups(label)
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
            group_data.setdefault(grp, {"spectra": [], "labs": []})
            group_data[grp]["spectra"].append(spectrum)
            group_data[grp]["labs"].append(lab)

    return group_data, skipped, len(df)


# ===================== 3. 统计计算 =====================
def intra_group_spectral_var(spectra: list[np.ndarray]) -> list[float]:
    if len(spectra) < 2:
        return [0.0]
    arr = np.array(spectra)
    mean = arr.mean(axis=0)
    return [float(np.mean((s - mean) ** 2)) for s in arr]


def intra_group_delta_e(labs: list[np.ndarray]) -> list[float]:
    if len(labs) < 2:
        return [0.0]
    arr = np.array(labs)
    mean_lab = arr.mean(axis=0)
    return [float(colour.delta_E(lab, mean_lab, method="CIE 1976")) for lab in arr]


def sort_groups(groups: list[str]) -> list[str]:
    return sorted(groups, key=lambda g: int(re.search(r"\d+", g).group()))


def compute_stats(group_data: dict, pigment_names: dict) -> tuple[list[str], dict, list, list]:
    groups = sort_groups(list(group_data.keys()))
    stats = {}
    var_data = []
    delta_e_data = []

    for grp in groups:
        spectra = group_data[grp]["spectra"]
        labs = group_data[grp]["labs"]
        var_vals = intra_group_spectral_var(spectra)
        de_vals = intra_group_delta_e(labs)
        var_data.append(var_vals)
        delta_e_data.append(de_vals)

        stats[grp] = {
            "n": len(spectra),
            "name": pigment_names.get(grp, grp),
            "var_mean": float(np.mean(var_vals)),
            "var_std": float(np.std(var_vals, ddof=1)) if len(var_vals) > 1 else 0.0,
            "var_median": float(np.median(var_vals)),
            "de_mean": float(np.mean(de_vals)),
            "de_std": float(np.std(de_vals, ddof=1)) if len(de_vals) > 1 else 0.0,
            "de_median": float(np.median(de_vals)),
            "de_max": float(np.max(de_vals)),
        }

    return groups, stats, var_data, delta_e_data


# ===================== 4. 输出 =====================
def print_report(groups, stats, valid_rows, skipped, total_assignments):
    overall_var = float(np.mean([stats[g]["var_mean"] for g in groups]))
    overall_de = float(np.mean([stats[g]["de_mean"] for g in groups]))
    overall_de_max = max(stats[g]["de_max"] for g in groups)

    print("\n" + "=" * 90)
    print("12 类颜料组内一致性统计")
    print("=" * 90)
    header = (
        f"{'类别':<6} {'颜料':<10} {'N':>4} "
        f"{'MSE均值±SD':>18} {'MSE中位':>10} "
        f"{'ΔE均值±SD':>14} {'ΔE中位':>8} {'ΔE最大':>8}"
    )
    print(header)
    print("-" * 90)

    for grp in groups:
        s = stats[grp]
        print(
            f"{grp:<6} {s['name']:<10} {s['n']:>4} "
            f"{s['var_mean']:.5f}±{s['var_std']:.5f} "
            f"{s['var_median']:>10.5f} "
            f"{s['de_mean']:.3f}±{s['de_std']:.3f} "
            f"{s['de_median']:>8.3f} "
            f"{s['de_max']:>8.3f}"
        )

    print("=" * 90)
    print(f" 有效样本行数: {valid_rows}（跳过 {skipped} 行）")
    print(f" 分组计数: {total_assignments}（混合样本按所含颜料类别分别计入）")
    print(f" 总体 MSE 均值: {overall_var:.5f}")
    print(f" 总体 ΔE 均值: {overall_de:.3f}")
    print(f" 总体 ΔE 最大: {overall_de_max:.3f}")
    print("=" * 90 + "\n")

    return overall_var, overall_de, overall_de_max


def export_excel(groups, stats, overall_var, overall_de, overall_de_max, total_assignments):
    rows = []
    for grp in groups:
        s = stats[grp]
        rows.append({
            "Group": grp,
            "Pigment": s["name"],
            "N": s["n"],
            "Var_Mean": round(s["var_mean"], 5),
            "Var_SD": round(s["var_std"], 5),
            "Var_Median": round(s["var_median"], 5),
            "DE_Mean": round(s["de_mean"], 3),
            "DE_SD": round(s["de_std"], 3),
            "DE_Median": round(s["de_median"], 3),
            "DE_Max": round(s["de_max"], 3),
        })

    rows.append({
        "Group": "Overall",
        "Pigment": "All",
        "N": total_assignments,
        "Var_Mean": round(overall_var, 5),
        "Var_SD": "",
        "Var_Median": "",
        "DE_Mean": round(overall_de, 3),
        "DE_SD": "",
        "DE_Median": "",
        "DE_Max": round(overall_de_max, 3),
    })

    pd.DataFrame(rows).to_excel(OUTPUT_EXCEL, index=False, sheet_name="Statistics")
    print(f"统计表已保存: {OUTPUT_EXCEL}")


def plot_figures(groups, stats, var_data, delta_e_data):
    colors = [PIGMENT_COLORS.get(g, "#888888") for g in groups]
    x_pos = np.arange(len(groups))

    bp_kwargs = dict(
        patch_artist=True,
        notch=False,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2, color="#444444"),
        capprops=dict(linewidth=1.2, color="#444444"),
        flierprops=dict(marker="o", markersize=4, alpha=0.5, markerfacecolor="red"),
        widths=0.6,
    )

    def color_boxes(bp):
        for patch, grp in zip(bp["boxes"], groups):
            patch.set_facecolor(PIGMENT_COLORS.get(grp, "#888888"))
            patch.set_alpha(0.85)
            patch.set_edgecolor(PIGMENT_EDGE.get(grp, "black"))
            patch.set_linewidth(1.2)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Pigment Quality Control: Spectral Variance & Color Difference (ΔE)",
        fontsize=16,
        fontweight="bold",
    )

    # (A) 光谱 MSE 箱线图
    ax = axes[0, 0]
    bp = ax.boxplot(var_data, positions=x_pos, tick_labels=groups, **bp_kwargs)
    color_boxes(bp)
    ax.set_ylabel("Spectral Variance (MSE)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pigment Group", fontsize=12, fontweight="bold")
    ax.set_title("(A) Boxplot: Intra-group Spectral Variance", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    # (B) 光谱 MSE 误差棒图
    ax = axes[0, 1]
    var_means = [stats[g]["var_mean"] for g in groups]
    var_stds = [stats[g]["var_std"] for g in groups]
    ax.bar(x_pos, var_means, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
    ax.errorbar(x_pos, var_means, yerr=var_stds, fmt="none", ecolor="black",
                capsize=5, capthick=2, linewidth=1.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Spectral Variance (MSE)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pigment Group", fontsize=12, fontweight="bold")
    ax.set_title("(B) Error Bar: Mean ± SD of Spectral Variance", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    # (C) ΔE 箱线图
    ax = axes[1, 0]
    bp = ax.boxplot(delta_e_data, positions=x_pos, tick_labels=groups, **bp_kwargs)
    color_boxes(bp)
    ax.set_ylabel("ΔE (CIE 1976)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pigment Group", fontsize=12, fontweight="bold")
    ax.set_title("(C) Boxplot: Intra-group Color Difference (ΔE)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    # (D) ΔE 误差棒图
    ax = axes[1, 1]
    de_means = [stats[g]["de_mean"] for g in groups]
    de_stds = [stats[g]["de_std"] for g in groups]
    ax.bar(x_pos, de_means, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
    ax.errorbar(x_pos, de_means, yerr=de_stds, fmt="none", ecolor="black",
                capsize=5, capthick=2, linewidth=1.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups)
    ax.set_ylabel("ΔE (CIE 1976)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pigment Group", fontsize=12, fontweight="bold")
    ax.set_title("(D) Error Bar: Mean ± SD of ΔE", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT_FIG, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"图表已保存: {OUTPUT_FIG}")


# ===================== 5. 主程序 =====================
def main():
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"读取训练总表: {LAB_TABLE}")

    pigment_names = load_pigment_names()
    group_data, skipped, total_rows = load_group_data()

    if not group_data:
        print("没有可用数据。")
        return

    print(f"训练总表共 {total_rows} 行，跳过 {skipped} 行。")

    groups, stats, var_data, delta_e_data = compute_stats(group_data, pigment_names)
    total_assignments = sum(stats[g]["n"] for g in groups)

    overall_var, overall_de, overall_de_max = print_report(
        groups, stats, total_rows - skipped, skipped, total_assignments
    )
    export_excel(groups, stats, overall_var, overall_de, overall_de_max, total_assignments)
    plot_figures(groups, stats, var_data, delta_e_data)

    print("处理完成。")


if __name__ == "__main__":
    main()
