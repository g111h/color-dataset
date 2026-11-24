"""Verify and report the paired spectral perturbation experiment."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import colour
import numpy as np
import pandas as pd
from scipy.stats import t

from summarize_five_seed import PRED, TRUE, align_predictions, metrics, sha
from train_ablation_seeds import read_csv, read_json, write_csv, write_json
from train_perturbation_seeds import LEGACY, MC_REPLICATES, SEEDS, WAVELENGTHS, coefficients, perturbed_lab


def summarize(values, simulation=False):
    values = np.asarray(values, dtype=float)
    mean, sd = values.mean(), values.std(ddof=1)
    if simulation:
        low, high = np.percentile(values, [2.5, 97.5])
    else:
        half = t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))
        low, high = mean - half, mean + half
    return {"mean": float(mean), "sample_sd": float(sd), "n": len(values),
            "interval95_low": float(low), "interval95_high": float(high)}


def verify_predictions(run, protocol, per_seed, manifest):
    data_path = run / "inputs/archived_training_table.csv"
    frozen = read_csv(data_path).set_index("Label")
    axes = ["L", "a", "b"]
    train_ids = manifest.loc[manifest.split.eq("train"), "sample_id"].tolist()
    raw = frozen.loc[train_ids, [f"{w}nm_reflectance" for w in WAVELENGTHS]].to_numpy(float)
    baseline = frozen.loc[train_ids, [f"{w}nm_baseline" for w in WAVELENGTHS]].to_numpy(float)
    spectra = raw / baseline
    with np.load(LEGACY / "inputs/verified_spectra.npz", allow_pickle=False) as inputs:
        basis = inputs["xyz_basis"]
    whitepoint = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
    reference = Path(protocol["reference"])
    aligned, comparisons = [], []
    for seed in SEEDS:
        levels = per_seed.loc[per_seed.training_seed.eq(seed)]
        assert levels.initial_parameters_sha256.nunique() == 1
    for row in per_seed.itertuples():
        folder = run / row.checkpoint
        assert sha(folder) == row.checkpoint_sha256
        folder = folder.parent
        labels_path = folder / "training_targets.csv"
        assert sha(labels_path) == row.training_targets_sha256
        targets = read_csv(labels_path)
        assert targets.sample_id.tolist() == train_ids
        expected = frozen.loc[targets.sample_id, axes].to_numpy(np.float32)
        np.testing.assert_array_equal(targets[["original_" + axis for axis in axes]], expected)
        epsilon = coefficients(row.percent, len(targets), 2, row.training_seed)
        np.testing.assert_array_equal(targets.epsilon, epsilon)
        changed = targets[["perturbed_" + axis for axis in axes]].to_numpy()
        if row.percent == 0:
            np.testing.assert_array_equal(changed, expected)
        else:
            regenerated, channels, samples = perturbed_lab(spectra, epsilon, basis, whitepoint)
            np.testing.assert_array_equal(changed, regenerated.astype(np.float32))
            assert (channels, samples) == (row.clipped_channels, row.clipped_samples)
        shift, _, _ = metrics(changed, expected.astype(float))
        for key in ("de76_mean", "de00_mean"):
            np.testing.assert_allclose(getattr(row, "training_target_" + key), shift[key], rtol=0, atol=1e-12)
        for split in ("val", "test"):
            ids = manifest.loc[manifest.split.eq(split), "sample_id"].tolist()
            expected = frozen.loc[ids, axes].to_numpy(np.float32).astype(float)
            frame = read_csv(folder / f"predictions_{split}.csv")
            assert frame.percent.eq(row.percent).all()
            frame = align_predictions(frame, manifest, ids, expected, row.training_seed, split=split)
            values, de76, de00 = metrics(frame[PRED].to_numpy(float), frame[TRUE].to_numpy(float))
            np.testing.assert_allclose(frame.de76, de76, rtol=0, atol=1e-12)
            np.testing.assert_allclose(frame.de00, de00, rtol=0, atol=1e-12)
            if split == "val":
                np.testing.assert_allclose(row.validation_de76_mean, values["de76_mean"], rtol=0, atol=1e-12)
                continue
            for key, value in values.items():
                np.testing.assert_allclose(getattr(row, key), value, rtol=0, atol=1e-12)
            aligned.append(frame)
            if row.percent == 0:
                old = read_csv(reference / "runs" / f"seed_{row.training_seed}" / "predictions_test.csv")
                old = align_predictions(old, manifest, ids, expected, row.training_seed)
                old_values, _, _ = metrics(old[PRED].to_numpy(float), old[TRUE].to_numpy(float))
                comparisons.append({"training_seed": row.training_seed,
                                    "max_abs_Lab_prediction_diff": float(np.max(np.abs(frame[PRED].to_numpy() - old[PRED].to_numpy()))),
                                    **{key + "_reference": old_values[key] for key in ("de76_mean", "de00_mean")},
                                    **{key + "_new": values[key] for key in ("de76_mean", "de00_mean")}})
    predictions = pd.concat(aligned, ignore_index=True)
    assert len(predictions) == int(per_seed.n_test.sum())
    assert not predictions.duplicated(["percent", "training_seed", "sample_id"]).any()
    return predictions, comparisons


def plot(report, summary, per_seed, levels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.labelsize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.7), layout="constrained")
    for row, (section, label) in enumerate((("target_mc", "Target shift"), ("test", "Test error"))):
        for col, (metric, symbol) in enumerate((("de76_mean", r"$\Delta E_{76}$"),
                                                ("de00_mean", r"$\Delta E_{00}$"))):
            ax = axes[row, col]
            selected = summary.loc[summary.section.eq(section) & summary.metric.eq(metric)]
            if section == "test":
                for _, part in per_seed.groupby("training_seed", sort=True):
                    ax.plot(part.percent, part[metric], color="#a3a9b0", lw=0.9, alpha=0.8, zorder=1)
            ax.errorbar(selected.percent, selected["mean"], yerr=selected.sample_sd,
                        fmt="o-", color="#144b72", capsize=3, lw=1.5, ms=4.8, zorder=3)
            ax.set_title(f"({chr(97 + 2 * row + col)}) {label}", loc="left", weight="bold")
            ax.set_ylabel(f"Mean {symbol}")
            ax.set_xticks(levels, ["0%" if level == 0 else f"±{level}%" for level in levels])
            ax.grid(axis="y", alpha=0.23)
            if row == 1:
                ax.set_xlabel("Reflectance perturbation bound")
    fig.savefig(report / "spectral_perturbation.pdf")
    fig.savefig(report / "spectral_perturbation.png", dpi=300)
    plt.close(fig)


def historical_comparison(table, per_seed, controls, levels, gpu, historical_gpu):
    baseline = pd.DataFrame(controls).set_index("training_seed")
    rows, differences = [], []
    for row, level in zip(table, levels):
        original = row.copy()
        row = {"Perturbation": original.pop("Perturbation"),
               "Training GPU": historical_gpu if level == 0 else gpu, **original}
        current = per_seed.loc[per_seed.percent.eq(level)].set_index("training_seed")
        for metric, symbol in (("de76_mean", "ΔE₇₆"), ("de00_mean", "ΔE₀₀")):
            clean = baseline[metric + "_reference"]
            if level == 0:
                row["Test " + symbol] = f"{clean.mean():.4f} ± {clean.std(ddof=1):.4f}"
                continue
            assert clean.index.tolist() == current.index.tolist()
            values = current[metric]
            relative = 100 * (values - clean) / clean
            row["Change " + symbol + " (%)"] = f"{relative.mean():+.2f}"
            differences.extend({"percent": level, "training_seed": seed, "metric": metric,
                                "training_gpu": gpu, "baseline_gpu": historical_gpu,
                                "baseline": clean.loc[seed], "perturbed": values.loc[seed],
                                "difference": values.loc[seed] - clean.loc[seed],
                                "relative_change_percent": relative.loc[seed]} for seed in clean.index)
        rows.append(row)
    return rows, differences


def build(run, report, make_figure):
    status = read_json(run / "status.json")
    protocol = read_json(run / "protocol.json")
    levels = tuple(protocol["levels_percent"])
    total = len(levels) * len(SEEDS)
    assert status["status"] == "complete" and status["completed_trainings"] == total
    gpu = read_json(run / "environment.json")["gpu_name"]
    assert all(sha(Path(path)) == digest for path, digest in protocol["protected_files"].items())
    assert all(sha(run / path) == digest for path, digest in protocol["source_hashes"].items())
    manifest = read_csv(run / "inputs/split_manifest.csv")
    mc = read_csv(run / "target_monte_carlo.csv")
    per_seed = read_csv(run / "per_seed_metrics.csv")
    assert len(mc) == len(levels) * MC_REPLICATES and mc.n_samples.eq(896).all()
    assert len(per_seed) == total
    predictions, controls = verify_predictions(run, protocol, per_seed, manifest)
    test_metrics = [column for column in per_seed if column == "mae_Lab" or column.startswith(("de76_", "de00_"))]
    clean = per_seed.loc[per_seed.percent.eq(0)].set_index("training_seed")
    summary, paired = [], []
    for percent in levels:
        target = mc.loc[mc.percent.eq(percent)]
        test = per_seed.loc[per_seed.percent.eq(percent)].set_index("training_seed")
        assert target.mc.tolist() == list(range(MC_REPLICATES))
        assert test.index.tolist() == clean.index.tolist() == list(SEEDS)
        for metric in test_metrics:
            summary.extend([
                {"percent": percent, "section": "target_mc", "metric": metric, "interval_type": "empirical simulation interval",
                 **summarize(target[metric], simulation=True)},
                {"percent": percent, "section": "test", "metric": metric, "interval_type": "seed mean t interval",
                 **summarize(test[metric])},
            ])
            delta = test[metric] - clean[metric]
            relative = 100 * delta / clean[metric].where(clean[metric].ne(0))
            for seed, value in delta.items():
                paired.append({"percent": percent, "training_seed": seed, "metric": metric,
                               "baseline": clean.loc[seed, metric], "perturbed": test.loc[seed, metric],
                               "difference": value, "relative_change_percent": relative.loc[seed]})
            summary.append({"percent": percent, "section": "paired_absolute", "metric": metric,
                            "interval_type": "paired seed mean t interval", **summarize(delta)})
            if relative.notna().all():
                summary.append({"percent": percent, "section": "paired_relative_percent", "metric": metric,
                                "interval_type": "paired seed mean t interval", **summarize(relative)})
    index = {(row["percent"], row["section"], row["metric"]): row for row in summary}
    table = []
    for percent in levels:
        row = {"Perturbation": f"±{percent}%" if percent else "0%"}
        for scientific, name, prefix, symbol in (
            ("target_mc", "Target", "de76", "ΔE₇₆"), ("target_mc", "Target", "de00", "ΔE₀₀"),
            ("test", "Test", "de76", "ΔE₇₆"), ("test", "Test", "de00", "ΔE₀₀"),
        ):
            stats = index[percent, scientific, prefix + "_mean"]
            row[name + " " + symbol] = f'{stats["mean"]:.4f} ± {stats["sample_sd"]:.4f}' if percent or name == "Test" else "0.0000"
        for prefix, symbol in (("de76", "ΔE₇₆"), ("de00", "ΔE₀₀")):
            stats = index[percent, "paired_relative_percent", prefix + "_mean"]
            row["Change " + symbol + " (%)"] = f'{stats["mean"]:+.2f}' if percent else "—"
        table.append(row)
    report.mkdir(parents=True, exist_ok=False)
    for name in ("environment.json", "protocol.json", "spectral_verification.json", "per_seed_metrics.csv",
                 "target_monte_carlo.csv"):
        shutil.copy2(run / name, report / name)
    shutil.copy2(run / "inputs/split_manifest.csv", report / "split_manifest.csv")
    write_csv(report / "table_12.csv", table)
    historical, historical_pairs = historical_comparison(table, per_seed, controls, levels, gpu,
                                                           protocol["reference_gpu"])
    write_csv(report / "table_12_historical_control.csv", historical)
    write_csv(report / "paired_historical_control.csv", historical_pairs)
    write_csv(report / "summary_statistics.csv", summary)
    write_csv(report / "paired_seed_differences.csv", paired)
    write_csv(report / "control_comparison.csv", controls)
    write_csv(report / "aligned_test_predictions.csv", predictions)
    max_device_difference = max(row["max_abs_Lab_prediction_diff"] for row in controls)
    if make_figure:
        plot(report, pd.DataFrame(summary), per_seed, levels)
    new = status.get("new_trainings", total)
    reused = status.get("reused_trainings", 0)
    lines = [
        "# CSP-Net 光谱扰动敏感性", "",
        f"训练种子为 17、31、42、54、94，固定划分种子为 42。{len(levels)} 个水平各训练五次，"
        f"共 {total} 次，均在 {gpu} 上完成。此次新增训练 {new} 次，复用已有结果 {reused} 次。"
        "验证集和测试集各 134 个样本，保留原始标签。", "",
        "每个混合样品抽取一个均匀分布的乘性系数，所有波长共用该系数。"
        "Target ΔE 基于 896 个混合样品和每水平 100 次 Monte Carlo。"
        "Test ΔE 基于用 628 个训练目标重新训练所得的五个模型。"
        "两者都先在每次模拟或训练中计算平均 ΔE，再报告均值 ± 样本标准差。"
        "Change (%) 是同种子相对各自 0% 对照的变化率，再在五个种子间取平均。", "",
        "| " + " | ".join(table[0]) + " |", "| --- | " + " | ".join(["---:"] * (len(table[0]) - 1)) + " |",
        *["| " + " | ".join(row.values()) + " |" for row in table], "",
        f"±{max(levels)}% 条件的平均测试色差配对变化", "",
    ]
    for metric, symbol in (("de76_mean", "ΔE₇₆"), ("de00_mean", "ΔE₀₀")):
        effect = index[max(levels), "paired_absolute", metric]
        lines.append(f'- {symbol} **{effect["mean"]:+.4f}**，95% t 区间 '
                     f'[{effect["interval95_low"]:+.4f}, {effect["interval95_high"]:+.4f}]')
    lines.extend([
        "", "训练运行之间的波动同时包含初始化种子和扰动样本的随机性。结论限于指定的样品级乘性"
        "反射率扰动。仪器测量重复性需要重复实测。", "",
        f"与 {protocol['reference_gpu']} 上的 0% 参考模型逐项比较，"
        f"两批 0% 测试预测的最大 Lab 坐标差为 {max_device_difference:.6g}。"
        "表中配对变化均以本次同硬件 0% 对照为基准。", "",
        "[逐种子指标](per_seed_metrics.csv) · [配对差值](paired_seed_differences.csv) · "
        "[完整统计及区间](summary_statistics.csv) · [对照比较](control_comparison.csv) · "
        "[逐样本测试预测](aligned_test_predictions.csv)", "",
        "历史对照表采用原 RTX 4090 的 0% 结果。该表中的变化包含训练环境差异和扰动影响。"
        " [历史对照表](table_12_historical_control.csv) · [历史对照逐种子差值](paired_historical_control.csv)", "",
    ])
    if make_figure:
        lines.extend(["[实验图 PDF](spectral_perturbation.pdf) · [实验图 PNG](spectral_perturbation.png)", "",
                      f"实线和误差条表示均值 ± 样本标准差。测试误差图的灰线连接同一种子的 {len(levels)} 个条件。", ""])
    (report / "README.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(report / "verification.json", status | {
        "test_predictions_independently_recomputed": len(predictions),
        "baseline_comparison_max_abs_Lab": max_device_difference,
        "paired_rows": len(paired),
    })
    print(f"Verified and saved the report at {report}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", action="store_true", help="Save PDF and PNG figures using Matplotlib.")
    command = parser.parse_args()
    build(command.run.resolve(), command.output.resolve(), command.figure)


if __name__ == "__main__":
    main()
