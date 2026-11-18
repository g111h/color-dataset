# -*- coding: utf-8 -*-
"""Paper figure: sRGB occupancy, hue coverage, and class-wise chroma."""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
    FONT_SIZE_COLORBAR_LABEL,
    FONT_SIZE_COLORBAR_TICK,
    FONT_SIZE_TICK,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"
LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
OUTPUT_SVG = DATA_DESIGN_DIR / "findings_srgb_hue_chroma_distribution.svg"
OUTPUT_PDF = DATA_IMAGE_DIR / "findings_srgb_hue_chroma_distribution.pdf"

CLASS_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#FACF1E",
    "C5": "#23A782", "C6": "#1D4FE2", "C7": "#FFEFE1", "C8": "#CB3A56",
    "C9": "#2F5582", "C10": "#211815", "C11": "#9662A2", "C12": "#A2CE92",
}
GROUP_PATTERN = re.compile(r"^(C\d+)-\d+$", re.IGNORECASE)
RNG = np.random.default_rng(20260706)


def read_lab_table() -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            df = pd.read_csv(LAB_TABLE, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError(f"Unable to read {LAB_TABLE}")
    required = {"Label", "L", "a", "b"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df.dropna(subset=["Label", "L", "a", "b"]).copy()


def add_color_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    lab = df[["L", "a", "b"]].to_numpy(dtype=float)
    rgb = np.clip(colour.XYZ_to_sRGB(colour.Lab_to_XYZ(lab)), 0.0, 1.0)
    df[["R", "G", "B"]] = rgb
    df["Chroma"] = np.hypot(df["a"], df["b"])
    df["Hue"] = np.mod(np.degrees(np.arctan2(df["b"], df["a"])), 360.0)
    return df


def extract_all_membership(label: str) -> list[str]:
    groups: list[str] = []
    for part in str(label).split("+"):
        match = GROUP_PATTERN.match(part.strip())
        if match:
            group = match.group(1).upper()
            if group not in groups:
                groups.append(group)
    return groups


def draw_lab_gamut(ax, df: pd.DataFrame) -> None:
    rgb = df[["R", "G", "B"]].to_numpy(dtype=float)
    ab = df[["a", "b"]].to_numpy(dtype=float)
    hull = ConvexHull(ab)
    ax.add_patch(Polygon(ab[hull.vertices], closed=True, facecolor="#8EC5E8",
                         edgecolor="#397BA8", linewidth=1.0, alpha=0.14, zorder=1))

    corner_rgb = np.array([
        [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 1, 1], [0, 0, 1], [1, 0, 1],
    ], dtype=float)
    corner_lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(corner_rgb))
    gamut_ab = corner_lab[:, 1:3]
    ax.add_patch(Polygon(gamut_ab, closed=True, fill=False, edgecolor="#999999",
                         linestyle="--", linewidth=1.0, alpha=0.85, zorder=2))
    density = ax.hexbin(ab[:, 0], ab[:, 1], gridsize=28, cmap="YlOrRd", mincnt=1,
                        alpha=0.36, edgecolors="none", zorder=3)
    ax.scatter(ab[:, 0], ab[:, 1], c=rgb, s=12, alpha=0.72,
               edgecolors="white", linewidths=0.18, zorder=4)
    for point, label, color in zip(
        corner_lab,
        ["Red", "Yellow", "Green", "Cyan", "Blue", "Magenta"],
        ["red", "gold", "green", "cyan", "blue", "magenta"],
    ):
        x, y = point[1], point[2]
        right = x > 90
        ax.scatter(x, y, s=30, color=color, edgecolors="white", linewidths=0.5, zorder=5)
        ax.annotate(label, (x, y), xytext=(-4 if right else 4, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center", color=color,
                    fontsize=FONT_SIZE_ANNOTATION)
    # Keep the density scale entirely inside the unused lower-left panel area.
    cax = ax.inset_axes([0.075, 0.075, 0.38, 0.028])
    cbar = ax.figure.colorbar(density, cax=cax, orientation="horizontal")
    cbar.set_label("Density", fontsize=FONT_SIZE_COLORBAR_LABEL, labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(axis="x", labelsize=FONT_SIZE_COLORBAR_TICK, pad=1)
    ax.set_xlim(-110, 115); ax.set_ylim(-115, 105)
    ax.set_xlabel("a* (green ↔ red)"); ax.set_ylabel("b* (blue ↔ yellow)")
    ax.set_title("(a) CIELAB Gamut Occupancy", pad=12)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.30)
    ax.set_aspect("equal", adjustable="box")


def hue_coverage(hue: np.ndarray, bin_width: float = 5.0) -> tuple[float, float]:
    counts, _ = np.histogram(hue, bins=np.arange(0.0, 360.0 + bin_width, bin_width))
    # Robust coverage: ignore isolated hues representing <0.4% of all samples.
    threshold = max(2, int(np.ceil(len(hue) * 0.004)))
    covered = float(np.count_nonzero(counts >= threshold) * bin_width)
    return covered, 100.0 * covered / 360.0


def draw_hue_histogram(ax, df: pd.DataFrame) -> None:
    hue = df["Hue"].to_numpy(dtype=float)
    edges = np.arange(0.0, 360.0 + 2.0, 2.0)
    counts, _ = np.histogram(hue, bins=edges)
    occupied = (counts > 0).astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    vivid_colors = plt.cm.hsv(centers / 360.0)[:, :3]
    paper_tone = np.array([0.93, 0.91, 0.86])
    muted_colors = 0.60 * vivid_colors + 0.40 * paper_tone
    ax.bar(edges[:-1], occupied, width=2.0, align="edge",
           color=muted_colors, edgecolor="none", alpha=0.96)
    covered = int(np.count_nonzero(occupied) * 2)
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    ax.set_ylim(0, 1); ax.set_yticks([0, 1])
    ax.set_xlabel("Hue angle (°)"); ax.set_ylabel("Occupancy")
    ax.set_title("(b) Hue Distribution", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    ax.text(0.98, 0.95, f"Hue coverage: {covered}° / 360° ({covered / 3.6:.1f}%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_ANNOTATION,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0})


def class_chroma(df: pd.DataFrame) -> dict[str, np.ndarray]:
    values = {group: [] for group in CLASS_COLORS}
    for row in df.itertuples(index=False):
        for group in extract_all_membership(row.Label):
            if group in values:
                values[group].append(float(row.Chroma))
    return {group: np.asarray(items) for group, items in values.items()}


def draw_chroma_distribution(ax, df: pd.DataFrame) -> None:
    grouped = class_chroma(df); groups = list(CLASS_COLORS)
    data = [grouped[group] for group in groups]; positions = np.arange(1, 13)
    violins = ax.violinplot(data, positions=positions, widths=0.78, showextrema=False)
    for body, group in zip(violins["bodies"], groups):
        body.set_facecolor(CLASS_COLORS[group]); body.set_edgecolor(CLASS_COLORS[group]); body.set_alpha(0.25)
    boxes = ax.boxplot(data, positions=positions, widths=0.25, patch_artist=True,
                       showfliers=False, medianprops={"color": "black", "linewidth": 1.2},
                       whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8})
    for patch, group in zip(boxes["boxes"], groups):
        patch.set_facecolor(CLASS_COLORS[group]); patch.set_alpha(0.72)
    for position, group, values in zip(positions, groups, data):
        ax.scatter(position + RNG.uniform(-0.18, 0.18, len(values)), values, s=7,
                   color=CLASS_COLORS[group], alpha=0.32, edgecolors="none", rasterized=True)
    global_min = min(values.min() for values in data)
    global_max = max(values.max() for values in data)
    ax.axhline(global_max, color="#8F3B32", linestyle="--", linewidth=1.25, zorder=6)
    ax.axhline(global_min, color="#3F6078", linestyle="--", linewidth=1.25, zorder=6)
    ax.set_xticks(positions, groups); ax.set_xlim(0.35, 12.65)
    ax.set_xlabel("Pigment group"); ax.set_ylabel("Chroma C*")
    ax.set_ylim(-5, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_title("(c) Class-Wise Chroma", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    ax.text(0.98, 0.95, f"Max: {global_max:.1f}\nMin: {global_min:.1f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_ANNOTATION,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0})


def analyze_hue_resolved_chroma() -> Path:
    """Analyze retained combinations by hue sector without invoking plotting.

    The A/2-degree and archived D65/2-degree tables are audited independently.
    N < 30 is a descriptive caution flag, not a sample-exclusion criterion.
    """
    import hashlib
    from datetime import datetime, timedelta, timezone

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    versions = (
        ("A_2deg", LAB_TABLE,
         "8e3c95a5640f7fcf25b9bb535604cc9d45651d0bf8ba7c963539f5f6bb4c4071", 165),
        ("D65_2deg", PROJECT_ROOT.parent / "color-dataset_reproduce_520_currentcode_olddata/data/Lab训练总表.csv",
         "004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb", 170),
    )
    # Read and hash existing artifacts only; none of their writers is called.
    images = sorted({p for root in PROJECT_ROOT.parent.glob("color-dataset*")
                     for folder in ("data_image", "data_design")
                     for p in (root / folder).rglob("*")
                     if p.is_file() and p.suffix.lower() in {".pdf", ".png", ".svg"}})
    protected = {p: digest(p) for p in images}
    protected.update({p: digest(p) for _, p, _, _ in versions})
    manifest_path = PROJECT_ROOT / (
        "reviewer_analysis/baseline_repro_ciede2000/"
        "baseline_seed42_20261108_212808_9af74b/split_manifest.csv"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Retained-combination ID manifest is missing: {manifest_path}")
    protected[manifest_path] = digest(manifest_path)
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    retained_ids = set(manifest["sample_id"])
    if len(manifest) != 896 or len(retained_ids) != 896:
        raise ValueError("Expected 896 unique retained combination IDs.")

    analyses = []
    for name, path, expected_hash, expected_occupancy in versions:
        if digest(path) != expected_hash:
            raise ValueError(f"Audited data version changed; verify its provenance first: {path}")
        if path == LAB_TABLE:
            source = read_lab_table()  # Reuse the unchanged original reader.
        else:
            for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
                try:
                    source = pd.read_csv(path, encoding=encoding, float_precision="round_trip")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise RuntimeError(f"Unable to read {path}")
        if len(source) != 944 or not source["Label"].is_unique:
            raise ValueError(f"Expected 944 uniquely labeled source rows: {path}")
        combinations = source.loc[source["Label"].astype(str).str.contains("+", regex=False)].copy()
        if len(combinations) != 896 or set(combinations["Label"]) != retained_ids:
            raise ValueError(f"Retained sample IDs differ from the formal manifest: {path}")
        lab = combinations[["L", "a", "b"]].to_numpy(dtype=float)
        if not np.isfinite(lab).all():
            raise ValueError(f"Non-finite retained Lab values: {path}")
        # Same raw-Lab formulas as add_color_coordinates; display RGB is not
        # needed for these statistics. No transformation of source Lab occurs.
        chroma = np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2)
        hue = np.mod(np.degrees(np.arctan2(lab[:, 2], lab[:, 1])), 360.0)
        valid = chroma > 0  # At C*=0, hue is undefined.
        lightness, chroma, hue = lab[valid, 0], chroma[valid], hue[valid]
        sector = np.floor(hue / 30.0).astype(int)
        if np.any((sector < 0) | (sector >= 12)):
            raise ValueError("Hue sectors must lie in [0, 12).")
        occupied = int(np.count_nonzero(np.histogram(hue, bins=np.arange(0, 362, 2))[0]))
        if occupied != expected_occupancy:
            raise ValueError(f"Unexpected audited 2-degree occupancy for {name}: {occupied}")
        rows = []
        for index in range(12):
            values, l_values = chroma[sector == index], lightness[sector == index]
            n = len(values)
            q1, median, q3, p90 = np.percentile(values, [25, 50, 75, 90], method="linear") if n else [np.nan] * 4
            l5, l95 = np.percentile(l_values, [5, 95], method="linear") if n else [np.nan] * 2
            n20 = int(np.count_nonzero(values >= 20))
            rows.append({"Hue_sector": f"[{index * 30}, {(index + 1) * 30})",
                         "N": n, "Median_C_ab": median, "Q1_C_ab": q1,
                         "Q3_C_ab": q3, "P90_C_ab": p90, "N_C_ab_ge20": n20,
                         "Proportion_C_ab_ge20": n20 / n if n else np.nan,
                         "L_P5": l5, "L_P95": l95, "Small_N_lt30": n < 30})
        result = pd.DataFrame(rows)
        np.testing.assert_array_equal(result["N"], np.histogram(hue, bins=np.arange(0, 361, 30))[0])
        assert int(result["N"].sum()) == int(valid.sum())
        assert int(result["N_C_ab_ge20"].sum()) == int(np.count_nonzero(chroma >= 20))
        analyses.append((name, path, result, int(valid.sum()), int((~valid).sum()), occupied))

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = PROJECT_ROOT / "reviewer_analysis/hue_chroma_audit" / f"hue_resolved_chroma_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    report = ["# Hue-resolved chroma analysis", "",
              "## 数据与计算口径", "",
              "两个色度版本分别分析，不合并样本或指标。只使用正式ID清单中的896个保留组合；额外48条单颜料输入记录和历史排除组合均不纳入。",
              "Chroma/Hue直接由保存的实测色度值计算：C*ab=sqrt(a*²+b*²)，h=atan2(b*,a*) mod 360°。未使用预测、候选配方或RGB值。",
              "12个区间为[0°,30°)、…、[330°,360°)。C*=0的色相未定义，排除并单独计数。",
              "分位数采用NumPy linear方法。CSV中的Proportion为区间内比例（0–1），下表以百分比展示。",
              "N<30标为样本量较少，仅提示P90等分位数解读应谨慎；不排除样本，不是统计显著性、精度保证或CIE分类标准。",
              "C*ab≥20是本分析的操作性阈值，不是CIE官方‘高彩度’等级。没有进行显著性检验。",
              f"样本ID清单：`{manifest_path.relative_to(PROJECT_ROOT).as_posix()}`；SHA-256 `{protected[manifest_path]}`。", ""]
    for name, path, result, n_valid, n_zero, occupied in analyses:
        csv_path = output_dir / f"hue_resolved_chroma_{name}.csv"
        result.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.17g")
        total20 = int(result["N_C_ab_ge20"].sum())
        first90 = int(result.iloc[:3]["N_C_ab_ge20"].sum())
        medians = result.loc[result["N"] > 0, "Median_C_ab"]
        low_n = result.loc[result["Small_N_lt30"], "Hue_sector"].tolist()
        report += [f"## {name}", "", f"数据：`{path}`；SHA-256 `{protected[path]}`。",
                   f"有效分析样本={n_valid}；零彩度排除={n_zero}；12区间N之和={int(result['N'].sum())}，校验通过。",
                   f"独立核验2°占据率：{occupied}/180={100 * occupied / 180:.2f}%。30°分区用于本表，不替代原2°分箱指标。", "",
                   "| 色相区间（°） | N | Median C* | Q1 | Q3 | P90 | N(C*≥20) | 区间内比例（%） | L* P5 | L* P95 | 小样本提示 |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for row in result.to_dict("records"):
            fmt = lambda value: f"{value:.2f}" if np.isfinite(value) else "NA"
            report.append(f"| {row['Hue_sector']} | {row['N']} | {fmt(row['Median_C_ab'])} | {fmt(row['Q1_C_ab'])} | "
                          f"{fmt(row['Q3_C_ab'])} | {fmt(row['P90_C_ab'])} | {row['N_C_ab_ge20']} | "
                          f"{fmt(100 * row['Proportion_C_ab_ge20'])} | {fmt(row['L_P5'])} | {fmt(row['L_P95'])} | "
                          f"{'N<30，谨慎解读' if row['Small_N_lt30'] else '—'} |")
        leaders = result.sort_values("N_C_ab_ge20", ascending=False).head(3)
        leader_text = "；".join(f"{r.Hue_sector}：{r.N_C_ab_ge20}个（区间内{100*r.Proportion_C_ab_ge20:.2f}%）"
                                for r in leaders.itertuples(index=False))
        report += ["", f"各区间彩度中位数为{medians.min():.2f}–{medians.max():.2f}，显示典型彩度随色相方向变化；这是描述性差异，不作显著性结论。",
                   f"C*≥20共{total20}个，其中[0°,90°)有{first90}个，占这一子集的{100 * first90 / total20:.2f}%。数量最多的三个区间为：{leader_text}。",
                   "区间样本数量本身不均衡，因此应同时查看数量、区间内比例和L*分位范围，不能只凭绝对数量判断彩度集中程度。",
                   f"N<30区间：{'、'.join(low_n) if low_n else '无'}。该标记不表示其余区间的分位数具有已知置信精度。", "",
                   f"### {name} 英文LaTeX结果描述", "", "```latex",
                   (f"For the CIELAB data under {'illuminant~A' if name == 'A_2deg' else 'illuminant~D65'} "
                    r"and the CIE 1931 $2^\circ$ standard observer, median chroma across the 12 "
                    f"$30^\\circ$ hue sectors ranged from {medians.min():.2f} to {medians.max():.2f}. "
                    f"Of the {total20} samples with $C_{{ab}}^*\\geq20$, {first90} "
                    f"({100 * first90 / total20:.2f}\\%) occurred within $0^\\circ\\leq h_{{ab}}<90^\\circ$. "
                    "Broad hue-angle occupancy therefore coexisted with hue-dependent chroma distributions; "
                    "it did not indicate uniform chroma coverage or establish perceptual color-gamut coverage. "
                    "Sector quantiles are descriptive, with sectors containing fewer than 30 samples flagged for caution."),
                   "```", ""]
    report += ["## 与现有论文图和91.7%表述的关系", "",
               "原脚本默认读取当前A/2°主表并绘制原图，其91.7%注释与165/180=91.67%对应。A_2deg附表与该图使用同一Lab数据版本，但本表严格限定896组合；原图读取944条有效记录。",
               "D65_2deg附表使用正式归档D65/2°Lab，170/180=94.44%。它是另一个色度口径，不能把其中的扇区彩度值不加标注地接到A版本图上。",
               "本次保留原图及论文当前91.7%的报告，不调整任何阈值维持该值。91.7%也不是94.44%在同一口径下的四舍五入结果；‘保守’措辞不消除数据版本区别。", "",
               "## 中文解释与Section 3.3表述建议", "",
               "两个版本的12个30°方向均有样本，但典型彩度、上分位彩度、C*≥20比例及明度分布随方向变化。较广的角度分布并不等于均匀的彩度覆盖。",
               "Hue-angle occupancy只记录角度方向是否出现；本分析增加了该方向上的径向彩度和明度分布描述，但仍没有定义参考色域或计算三维感知色域覆盖百分比。",
               "可据此描述‘色相方向多样，同时彩度在不同方向上受到不同程度限制’或‘色相多样性与较有限、非均匀的彩度分布并存’。应同时保留较高彩度子集的存在，避免把全部样本概括为低彩度。",
               "‘克制’‘典雅’等属于审美或艺术史解释。本分析未引入具体艺术史文献，不能直接证明这些判断，也不能声称已经证实与某文献一致；色度结果只能为后续有明确文献依据的讨论提供描述性证据。", "",
               "## 文件与运行方式", "",
               "新增功能位于原data_process/13_sRGB色相与彩度分布总览.py，不另建Python分析脚本。运行：", "",
               "```powershell", "./.venv/Scripts/python.exe -B 'color-dataset/data_process/13_sRGB色相与彩度分布总览.py' --hue-chroma-only", "```", "",
               "## 现有图片SHA-256验证", ""]
    changed = [str(path) for path, old_hash in protected.items() if digest(path) != old_hash]
    if changed:
        raise RuntimeError(f"Protected data/images changed: {changed}")
    report += [f"运行前后{len(images)}个现有PDF/PNG/SVG逐字节哈希一致；两个输入表及样本ID清单也保持不变。",
               "下表的SHA-256同时为运行前值和运行后值。分析分支未调用任何绘图或图片保存函数。", "",
               "| 图片路径（工作区相对） | SHA-256（前=后） |", "|---|---|"]
    report += [f"| `{path.relative_to(PROJECT_ROOT.parent).as_posix()}` | `{protected[path]}` |" for path in images]
    (output_dir / "REPORT_ZH.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Hue-resolved chroma analysis saved: {output_dir}")
    return output_dir


def main() -> None:
    DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    df = add_color_coordinates(read_lab_table())
    fig, axes = make_full_width_three_panel_figure()
    draw_lab_gamut(axes[0], df); draw_hue_histogram(axes[1], df); draw_chroma_distribution(axes[2], df)
    for ax in axes:
        apply_axis_typography(ax); apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax); apply_square_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF); plt.close(fig)
    print(f"Rows: {len(df):,}"); print(f"Saved: {OUTPUT_SVG}"); print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    import sys

    if "--hue-chroma-only" in sys.argv[1:]:
        analyze_hue_resolved_chroma()
    else:
        main()
