# -*- coding: utf-8 -*-
"""
绢布基底一致性验证

功能：
1. 读取 data_analysis/Lab基底总表.csv 中 20 个 silk 样本的 200-800nm 光谱列。
2. 使用 corrected_reflectance = reflectance / baseline * 100 做逐波长 baseline 归一化。
3. 绘制 380-780nm 可见光反射率曲线重叠图：灰线为单个样本，红线为平均曲线。
4. 基于 L*a*b* 计算 20 个样本两两 ΔE*ab，并绘制直方图。
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ===================== 1. 路径配置 =====================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_ANALYSIS_DIR / "Lab基底总表.csv"

SPECTRUM_STATS_FILE = DATA_ANALYSIS_DIR / "基底_光谱一致性统计.csv"
DELTA_E_DETAIL_FILE = DATA_ANALYSIS_DIR / "基底_样本间色差详细数据.csv"
DELTA_E_STATS_FILE = DATA_ANALYSIS_DIR / "基底_样本间色差统计.csv"

SPECTRUM_FIG_FILE = DATA_IMAGE_DIR / "基底_反射率曲线一致性.svg"
DELTA_E_FIG_FILE = DATA_IMAGE_DIR / "基底_样本间色差箱线散点图.svg"

SPECTRUM_WAVELENGTHS = list(range(380, 781))


# ===================== 2. 绘图配置 =====================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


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
    print(f"成功读取基底样本: {len(df)} 个")
    return df


def build_corrected_spectrum(df: pd.DataFrame):
    corrected = pd.DataFrame({"Label": df["Label"]})

    for wavelength in SPECTRUM_WAVELENGTHS:
        reflectance_col = f"{wavelength}nm_reflectance"
        baseline_col = f"{wavelength}nm_baseline"

        if reflectance_col not in df.columns or baseline_col not in df.columns:
            raise ValueError(f"缺少 {wavelength}nm 的 reflectance/baseline 列")

        reflectance = pd.to_numeric(df[reflectance_col], errors="coerce")
        baseline = pd.to_numeric(df[baseline_col], errors="coerce")
        corrected[f"{wavelength}nm"] = reflectance / baseline * 100.0

    return corrected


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


def plot_spectrum_curves(corrected: pd.DataFrame, stats: pd.DataFrame):
    labels = corrected["Label"].tolist()
    value_cols = [f"{wavelength}nm" for wavelength in SPECTRUM_WAVELENGTHS]
    values = corrected[value_cols].to_numpy(dtype=float)
    mean_curve = stats["mean_corrected_reflectance"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=160)

    for label, curve in zip(labels, values):
        ax.plot(
            SPECTRUM_WAVELENGTHS,
            curve,
            color="#9A9A9A",
            linewidth=0.9,
            alpha=0.42,
            label="_nolegend_",
        )

    ax.plot(
        SPECTRUM_WAVELENGTHS,
        mean_curve,
        color="#C92A2A",
        linewidth=2.6,
        label="20个样本平均反射率",
        zorder=10,
    )

    mean_std = float(stats["std_corrected_reflectance"].mean())
    max_std = float(stats["std_corrected_reflectance"].max())
    max_range = float(stats["range_corrected_reflectance"].max())

    ax.set_title(
        "绢布基底 20 个样本的 380-780nm 可见光反射率曲线一致性\n"
        "灰线 = 单个样本，红线 = 平均曲线，已按 baseline 归一化到 100",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlabel("Wavelength (nm)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Baseline-normalized reflectance (%)", fontsize=12, fontweight="bold")
    ax.set_xlim(380, 780)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.92)

    fig.text(
        0.5,
        0.015,
        f"样本数: {len(labels)} | 波段: 380-780nm | "
        f"平均标准差: {mean_std:.4f} | 最大标准差: {max_std:.4f} | 最大极差: {max_range:.4f}",
        ha="center",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.65", facecolor="lightyellow", alpha=0.85, edgecolor="gray"),
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(SPECTRUM_FIG_FILE, format="svg", bbox_inches="tight")
    plt.close(fig)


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


def plot_delta_e_box_scatter(detail: pd.DataFrame, stats: pd.DataFrame):
    values = detail["Delta_E_ab"].to_numpy(dtype=float)
    mean_delta_e = float(stats.loc[0, "mean_delta_e"])
    min_delta_e = float(stats.loc[0, "min_delta_e"])
    max_delta_e = float(stats.loc[0, "max_delta_e"])
    pairwise_count = int(stats.loc[0, "pairwise_count"])

    fig, ax = plt.subplots(figsize=(7.8, 6.5), dpi=160)

    box = ax.boxplot(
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
    ax.scatter(
        jitter_x,
        values,
        s=48,
        color="#4D95C7",
        edgecolors="white",
        linewidths=0.8,
        alpha=0.86,
        zorder=4,
        label=f"{pairwise_count} 组两两 ΔE",
    )

    ax.axhline(mean_delta_e, color="#C92A2A", linestyle="-", linewidth=2.0, alpha=0.82, label=f"平均 ΔE = {mean_delta_e:.4f}")
    ax.axhline(min_delta_e, color="#495057", linestyle="--", linewidth=1.9, alpha=0.82, label=f"最小 ΔE = {min_delta_e:.4f}")
    ax.axhline(max_delta_e, color="#F08C00", linestyle="--", linewidth=2.0, alpha=0.82, label=f"最大 ΔE = {max_delta_e:.4f}")

    ax.set_title(
        "绢布基底样本间两两色差分布（pairwise ΔE*ab）",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlim(0.55, 1.45)
    y_upper = max(1.08, max_delta_e * 1.18)
    ax.set_ylim(0, y_upper)
    ax.set_xticks([1])
    ax.set_xticklabels(["Selected silk substrates"], fontsize=11)
    ax.set_ylabel("Pairwise ΔE*ab", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.93, fontsize=9.5)

    pass_text = "是" if max_delta_e < 1.0 else "否"
    fig.text(
        0.5,
        0.02,
        f"两两比较数量: {pairwise_count} | 平均 ΔE*ab: {mean_delta_e:.4f} | "
        f"最大 ΔE*ab: {max_delta_e:.4f} | 是否全部 < 1: {pass_text}",
        ha="center",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.65", facecolor="lightyellow", alpha=0.85, edgecolor="gray"),
    )

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(DELTA_E_FIG_FILE, format="svg", bbox_inches="tight")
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
    plot_spectrum_curves(corrected, spectrum_stats)

    delta_e_detail, delta_e_stats = compute_pairwise_delta_e(df)
    plot_delta_e_box_scatter(delta_e_detail, delta_e_stats)

    print("生成完成:")
    print(f"  {SPECTRUM_STATS_FILE.name}")
    print(f"  {DELTA_E_DETAIL_FILE.name}")
    print(f"  {DELTA_E_STATS_FILE.name}")
    print(f"  {SPECTRUM_FIG_FILE.name}")
    print(f"  {DELTA_E_FIG_FILE.name}")


if __name__ == "__main__":
    main()
