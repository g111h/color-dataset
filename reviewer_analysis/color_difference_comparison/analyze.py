"""Post-hoc, paired CIE76/CIEDE2000 evaluation; never trains or edits inputs."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path

import colour
import matplotlib
import numpy as np
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "outputs/aaa_final/error_analysis/per_sample_test.csv"
SOURCE_SUMMARY = SOURCE.with_name("summary.json")
REFERENCE_URL = "https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt"
PAPER_URL = "https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/ciede2000noteCRNA.pdf"
THRESHOLDS = (1, 2, 3, 5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(values: np.ndarray) -> dict:
    result = {
        "count": len(values),
        "mean": float(np.mean(values)),
        "std_sample_ddof1": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "q25": float(np.percentile(values, 25, method="linear")),
        "median": float(np.median(values)),
        "q75": float(np.percentile(values, 75, method="linear")),
        "p90": float(np.percentile(values, 90, method="linear")),
        "p95": float(np.percentile(values, 95, method="linear")),
        "max": float(np.max(values)),
    }
    for threshold in THRESHOLDS:
        count = int(np.count_nonzero(values < threshold))
        result[f"lt{threshold}_count"] = count
        result[f"lt{threshold}_percent"] = count / len(values) * 100
    return result


def main() -> None:
    # This manifest was captured before adding analysis files. Fail on any change.
    original = json.loads((HERE / "original_files_sha256.json").read_text(encoding="utf-8"))
    changed = [name for name, digest in original.items()
               if not (ROOT / name).is_file() or sha256(ROOT / name) != digest]
    if changed:
        raise RuntimeError(f"Existing project files changed: {changed}")

    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 134 or len({row["label"] for row in rows}) != 134:
        raise ValueError("Expected 134 uniquely labelled test predictions.")
    true = np.array([[float(row[f"true_{axis}"]) for axis in ("L", "a", "b")] for row in rows])
    pred = np.array([[float(row[f"pred_{axis}"]) for axis in ("L", "a", "b")] for row in rows])
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Missing or nonfinite Lab values; no rows may be silently dropped.")
    reference_file = HERE / "ciede2000_reference_data.txt"
    reference = np.loadtxt(reference_file)
    if reference.shape != (34, 7):
        raise ValueError("Expected all 34 published reference pairs.")
    de76 = np.linalg.norm(pred - true, axis=1)
    # Reference domain preserves ordinary L*, a*, b* units; non-textile weights = 1.
    with domain_range_scale("reference"):
        de00 = np.asarray(delta_E_CIE2000(true, pred, textiles=False), dtype=np.float64)
        reference_actual = delta_E_CIE2000(reference[:, :3], reference[:, 3:6], textiles=False)
        np.testing.assert_allclose(reference_actual, reference[:, 6], atol=5e-5, rtol=0)
        np.testing.assert_allclose(delta_E_CIE2000(true, true, textiles=False), 0, atol=1e-12)
        np.testing.assert_allclose(delta_E_CIE2000(pred, true, textiles=False), de00, atol=1e-12)
    if not np.isfinite(de00).all() or np.any(de00 < 0):
        raise ValueError("Invalid CIEDE2000 output.")
    stored76 = np.array([float(row["delta_e76"]) for row in rows])
    np.testing.assert_allclose(de76, stored76, atol=3e-6, rtol=0)
    published = json.loads(SOURCE_SUMMARY.read_text(encoding="utf-8"))["splits"]["test"]
    np.testing.assert_allclose(np.mean(de76), published["delta_e76_mean"], atol=1e-5, rtol=0)
    if int(np.count_nonzero(de76 < 5)) != published["delta_e76_lt5_count"]:
        raise ValueError("The original Delta E76 < 5 result was not reproduced.")
    summaries = {"CIE76": describe(de76), "CIEDE2000": describe(de00)}
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        row["delta_e76_original"] = row.pop("delta_e76")
        row["delta_e76"] = float(de76[i])
        row["delta_e00"] = float(de00[i])
        for threshold in THRESHOLDS:
            row[f"delta_e76_lt{threshold}"] = int(de76[i] < threshold)
            row[f"delta_e00_lt{threshold}"] = int(de00[i] < threshold)
    write_csv(output / "per_sample_comparison.csv", rows)

    labels = {
        "count": "样本数", "mean": "平均值", "std_sample_ddof1": "标准差（样本，ddof=1）",
        "min": "最小值", "q25": "第25百分位数", "median": "中位数",
        "q75": "第75百分位数", "p90": "第90百分位数", "p95": "第95百分位数", "max": "最大值",
    }
    table = [{"统计项目": label, "CIE76（ΔE76）": summaries["CIE76"][key],
              "CIEDE2000（ΔE00）": summaries["CIEDE2000"][key]} for key, label in labels.items()]
    display_rows = []
    for key, label in labels.items():
        display_rows.append((label, *[str(summaries[m][key]) if key == "count" else f"{summaries[m][key]:.4f}"
                                     for m in summaries]))
    for threshold in THRESHOLDS:
        counts = [summaries[m][f"lt{threshold}_count"] for m in summaries]
        percents = [summaries[m][f"lt{threshold}_percent"] for m in summaries]
        table.extend([
            {"统计项目": f"色差 < {threshold}：数量", "CIE76（ΔE76）": counts[0], "CIEDE2000（ΔE00）": counts[1]},
            {"统计项目": f"色差 < {threshold}：比例（%）", "CIE76（ΔE76）": percents[0], "CIEDE2000（ΔE00）": percents[1]},
        ])
        display_rows.append((f"色差 < {threshold}：数量（比例）", *[
            f"{count}（{percent:.2f}%）" for count, percent in zip(counts, percents)]))
    write_csv(output / "summary_comparison.csv", table)

    edges = (0, 1, 2, 3, 5, np.inf)
    distributions = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        item = {"误差区间": f"[{lower}, {upper})" if np.isfinite(upper) else "≥5"}
        for metric, values in (("CIE76", de76), ("CIEDE2000", de00)):
            count = int(np.count_nonzero((values >= lower) & (values < upper)))
            item[f"{metric}_count"] = count
            item[f"{metric}_percent"] = count / len(values) * 100
        distributions.append(item)
    for metric in summaries:
        if sum(row[f"{metric}_count"] for row in distributions) != len(rows):
            raise ValueError("Error bins do not account for all predictions.")
    write_csv(output / "error_distribution.csv", distributions)
    write_csv(output / "reference_validation.csv", [
        {"case": i + 1, "expected_delta_e00": float(expected), "computed_delta_e00": float(actual),
         "absolute_difference": float(abs(expected - actual))}
        for i, (expected, actual) in enumerate(zip(reference[:, 6], reference_actual))])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = np.arange(len(distributions))
    for metric, values, color, offset in (("CIE76", de76, "#326A9D", -0.2),
                                          ("CIEDE2000", de00, "#CE792D", 0.2)):
        axes[0].bar(x + offset, [row[f"{metric}_percent"] for row in distributions],
                    width=0.4, label=metric, color=color)
        sorted_values = np.sort(values)
        axes[1].step(np.r_[0, sorted_values], np.r_[0, np.arange(1, len(rows) + 1) / len(rows) * 100],
                     where="post", label=metric, color=color)
    axes[0].set(xticks=x, xticklabels=["[0,1)", "[1,2)", "[2,3)", "[3,5)", ">=5"],
                xlabel="Color difference interval", ylabel="Test predictions (%)", title="Error distribution (n=134)")
    axes[1].set(xlabel="Color difference", ylabel="Cumulative proportion (%)", ylim=(0, 102),
                title="Empirical cumulative distribution")
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(output / "error_distribution.png", dpi=220)
    plt.close(fig)

    validation = {
        "reference_cases": 34,
        "reference_max_absolute_difference": float(np.max(np.abs(reference_actual - reference[:, 6]))),
        "reference_tolerance": 5e-5,
        "delta_e76_max_absolute_difference_from_original": float(np.max(np.abs(de76 - stored76))),
        "delta_e76_tolerance": 3e-6,
        "same_lab_identity_and_pair_symmetry": "passed",
        "distribution_counts_sum_to_134": True,
        "original_project_files_checked": len(original),
    }
    changed = [name for name, digest in original.items()
               if not (ROOT / name).is_file() or sha256(ROOT / name) != digest]
    if changed:
        raise RuntimeError(f"Existing files changed during analysis: {changed}")
    validation["original_project_files_unchanged"] = True
    result = {
        "source": SOURCE.relative_to(ROOT).as_posix(), "source_sha256": sha256(SOURCE),
        "source_summary_sha256": sha256(SOURCE_SUMMARY),
        "reference_data_url": REFERENCE_URL, "reference_data_sha256": sha256(reference_file),
        "reference_paper_url": PAPER_URL,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "colour_science": colour.__version__, "matplotlib": matplotlib.__version__},
        "settings": {"k_L": 1, "k_C": 1, "k_H": 1, "textiles": False,
                     "Lab_domain": "reference (ordinary L*, a*, b* units)",
                     "dtype": "float64", "std_ddof": 1, "percentile_method": "linear",
                     "threshold_operator": "strict < on unrounded values", "thresholds": THRESHOLDS,
                     "excluded_samples": 0, "split": "test", "training_performed": False},
        "metrics": summaries, "error_distribution": distributions, "validation": validation,
    }
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# CSP-Net 测试集色差对照", "", "同一批134个样本、同一份真实/预测 Lab；未重新训练。", "",
             "| 统计项目 | CIE76（ΔE76） | CIEDE2000（ΔE00） |", "|---|---:|---:|"]
    lines += [f"| {label} | {a} | {b} |" for label, a, b in display_rows]
    lines += ["", "## 误差分布", "", "| 区间 | CIE76：数量（比例） | CIEDE2000：数量（比例） |", "|---|---:|---:|"]
    lines += [f"| {row['误差区间']} | {row['CIE76_count']}（{row['CIE76_percent']:.2f}%） | "
              f"{row['CIEDE2000_count']}（{row['CIEDE2000_percent']:.2f}%） |" for row in distributions]
    lines += ["", "![误差分布与累计分布](error_distribution.png)", "", "## 计算口径与解读", "",
              "- ΔE76 为真实与预测 Lab 的欧氏距离；ΔE00 直接对同一对 Lab 计算，参数 kL=kC=kH=1。",
              "- 所有134个样本均纳入统计。标准差使用样本标准差（ddof=1），百分位数使用线性插值。",
              "- 比例按未四舍五入的色差严格 < 阈值计算；分布区间左闭右开，最后一档为 ≥5。",
              "- 1、2、3、5 是本次统一列出的统计界限；相同数字在两种指标中不代表相同感知差异。",
              "- ΔE00 数值较小反映度量方式变化，不能解释为模型训练或预测性能提升。",
              "- 本次未开展视觉实验；阈值比例不能直接证明不可察觉、文物修复可接受或实际再现效果。",
              "- 输入沿用已保存 Lab，不重新转换色空间；CSV 本身未记录白点/观察者，不能由本次分析独立确认测量条件。",
              "- ΔE76 与旧结果的微小数值差来自 float64 复算，论文的5.20和56.72%保持一致。", "",
              "## 验证", "",
              f"- Sharma 等公开34组参考数据全部通过（绝对容差5×10⁻⁵，最大差 {validation['reference_max_absolute_difference']:.8f}）。",
              f"- ΔE76 逐样本复核通过，最大差 {validation['delta_e76_max_absolute_difference_from_original']:.9f}。",
              f"- 原有项目 {len(original)} 个文件经 SHA-256 校验，内容全部保持不变。", "",
              f"参考：[Sharma, Wu & Dalal (2005)]({PAPER_URL})；[参考测试数据]({REFERENCE_URL})。", ""]
    (output / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"metrics": summaries, "validation": validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
