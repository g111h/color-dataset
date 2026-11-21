"""Train the three formal CSP-Net input ablations on the five-seed CUDA split."""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from summarize_five_seed import PRED, TRUE, align_predictions, metrics, sha

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT / "experiments/new_runs/gpu_seeds_17_31_42_54_94_VLE7Wt"
SEEDS = (17, 31, 42, 54, 94)
VARIANTS = {
    "cspnet": "CSP-Net (full input)",
    "without_mesh": "Without particle-size grade",
    "without_dilution": "Without dilution",
    "without_pigment_property": "Without pigment-property indicator",
}
FEATURES = {"without_mesh": "mesh", "without_dilution": "dilution",
            "without_pigment_property": "pigment_property"}
SIZES = {"train": 628, "val": 134, "test": 134}
MODEL_KEYS = ("numeric_dim", "pigment_hidden_dim", "pigment_output_dim", "pair_hidden_dim",
              "dropout", "output_dim", "head_type", "residual_blocks")
RELOCATED_ARGS = {"lab_csv", "train_csv", "rules_csv", "extra_rules_csv", "output_dir"}
REFERENCE_FILES = ("best.pt", "metrics.json", "status.json", "environment.json",
                   "predictions_val.csv", "predictions_test.csv")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def current_environment():
    settings = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "pandas", "scipy", "colour-science", "tqdm")},
        "device_requested": "cuda",
        "cuda_available": torch.cuda.is_available(),
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "relevant_environment": {name: os.environ.get(name) for name in settings},
    }


def check_selection(checkpoint, result):
    args = checkpoint["training_args"]
    best, best_epoch, stale = float("inf"), 0, 0
    history = result["history"]
    assert [row["epoch"] for row in history] == list(range(1, len(history) + 1))
    for row in history:
        value = row["val"]["delta_e76_mean"]
        if value < best - args["min_delta"]:
            best, best_epoch, stale = value, row["epoch"], 0
        else:
            stale += 1
        assert stale < args["patience"] or row is history[-1]
    assert checkpoint["best_epoch"] == result["best_epoch"] == best_epoch
    assert checkpoint["best_val_delta_e76"] == best
    assert len(history) <= args["epochs"]
    assert len(history) == args["epochs"] or stale == args["patience"]


def evaluate_checkpoint(checkpoint, records, args):
    from color_mix.data import make_loader
    from color_mix.features import PigmentFeatureEncoder, StandardScaler
    from color_mix.model import ResidualSymmetricMixNet

    config = checkpoint["model_config"]
    model = ResidualSymmetricMixNet(**{key: config[key] for key in MODEL_KEYS})
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to("cuda").eval()
    encoder = PigmentFeatureEncoder.from_dict(checkpoint["encoder"])
    scaler = StandardScaler.from_dict(checkpoint["target_scaler"])
    train_codes = sorted({code for r in records["train"] for code in (r.color_a, r.color_b)})
    saved_scaler = encoder.numeric_scaler.to_dict()
    encoder.fit_numeric_scaler(train_codes)
    fitted_target = StandardScaler.fit(np.stack([r.target_lab for r in records["train"]]))
    for key in ("mean", "std"):
        np.testing.assert_array_equal(getattr(scaler, key), getattr(fitted_target, key))
        np.testing.assert_array_equal(saved_scaler[key], getattr(encoder.numeric_scaler, key))
    predictions = {}
    with torch.no_grad():
        for split in ("val", "test"):
            loader = make_loader(records[split], encoder, scaler, batch_size=args["batch_size"], shuffle=False)
            values = [scaler.inverse_transform(model({k: v.to("cuda") for k, v in batch.items()}).cpu().numpy())
                      for batch in loader]
            predictions[split] = np.concatenate(values).astype(float)
    return predictions, sum(parameter.numel() for parameter in model.parameters())


def collect_run(folder, variant, seed, records, manifest, full_checkpoint, source_args):
    path = folder / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    result = read_json(folder / "metrics.json")
    args = checkpoint["training_args"]
    dropped = FEATURES.get(variant)
    assert args["seed"] == seed and args["device"] == "cuda"
    assert (args["split_seed"] if args["split_seed"] is not None else seed) == 42
    assert args["drop_input_feature"] == ([dropped] if dropped else [])
    assert checkpoint["split_sizes"] == result["split_sizes"] == SIZES
    if dropped:
        differences = {key for key in args.keys() | source_args.keys()
                       if args.get(key) != source_args.get(key)}
        assert differences <= RELOCATED_ARGS | {"drop_input_feature", "split_seed"}, differences
        full_config = full_checkpoint["model_config"]
        assert checkpoint["model_config"] == dict(full_config, numeric_dim=106, drop_input_features=[dropped])
    expected_features = [name for name in full_checkpoint["encoder"]["feature_names"] if name != dropped]
    assert checkpoint["encoder"]["feature_names"] == expected_features
    assert len(expected_features) == (106 if dropped else 107)
    assert all(f"pigment_C{i}" in expected_features for i in range(1, 13))
    assert sum(name.startswith("reflectance_") for name in expected_features) == 89
    check_selection(checkpoint, result)
    predictions, n_parameters = evaluate_checkpoint(checkpoint, records, args)
    assert n_parameters == (128003 if dropped else 128067)
    checkpoint_hash = sha(path)
    test_frame, test_metrics = None, None
    for split in ("val", "test"):
        ids = [r.label for r in records[split]]
        targets = np.stack([r.target_lab for r in records[split]]).astype(float)
        values, de76, de00 = metrics(predictions[split], targets)
        np.testing.assert_allclose(values["de76_mean"], result[split]["delta_e76_mean"], rtol=0, atol=5e-6)
        pred_path = folder / f"predictions_{split}.csv"
        if dropped:
            frame = pd.DataFrame(targets, columns=TRUE)
            frame[PRED] = predictions[split]
            frame.insert(0, "sample_id", ids)
            frame.insert(0, "split", split)
            frame.insert(0, "split_seed", 42)
            frame.insert(0, "training_seed", seed)
            frame.insert(0, "model", variant)
            frame["checkpoint_sha256"] = checkpoint_hash
            frame["de76"], frame["de00"] = de76, de00
            write_csv(pred_path, frame)
        saved = align_predictions(read_csv(pred_path), manifest, ids, targets, seed, split=split)
        if dropped:
            assert saved.checkpoint_sha256.eq(checkpoint_hash).all()
        else:
            assert saved.effective_split_seed.eq(42).all()
        np.testing.assert_array_equal(saved[PRED], predictions[split])
        np.testing.assert_allclose(saved.de76, de76, rtol=0, atol=1e-12)
        np.testing.assert_allclose(saved.de00, de00, rtol=0, atol=1e-12)
        if split == "test":
            test_frame = saved[["sample_id", "color_a", "color_b", *TRUE, *PRED, "de76", "de00"]].copy()
            test_frame.insert(0, "training_seed", seed)
            test_frame.insert(0, "model", variant)
            test_metrics = values
    row = {"model": variant, "training_seed": seed, "split_seed": 42, "n_test": SIZES["test"],
           "dropped_feature": dropped, "input_dim": len(expected_features), "parameters": n_parameters,
           "best_epoch": checkpoint["best_epoch"], "trained_epochs": len(result["history"]),
           "best_validation_de76": checkpoint["best_val_delta_e76"],
           "checkpoint": str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path),
           "checkpoint_sha256": checkpoint_hash, **test_metrics}
    return row, test_frame


def train_one(trainer, folder, args):
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "resolved_training_args.json", args)
    original_constructor = trainer.ResidualSymmetricMixNet

    def save_initial_state(*positional, **keywords):
        model = original_constructor(*positional, **keywords)
        torch.save(model.state_dict(), folder / "initial_model_state.pt")
        return model

    trainer.ResidualSymmetricMixNet = save_initial_state
    try:
        with (folder / "training.log").open("w", encoding="utf-8") as stream:
            with contextlib.redirect_stderr(stream):
                result = trainer.train(argparse.Namespace(**args))
    finally:
        trainer.ResidualSymmetricMixNet = original_constructor
    write_csv(folder / "training_history.csv",
              [{"epoch": row["epoch"], "train_mse_normalized": row["train_mse_normalized"],
                "validation_mean_de76": row["val"]["delta_e76_mean"], "lr": row["lr"]}
               for row in result["history"]])


def summarize(report, rows, frames):
    frame = pd.DataFrame(rows).sort_values(["model", "training_seed"])
    assert len(frame) == len(VARIANTS) * len(SEEDS)
    assert not frame.duplicated(["model", "training_seed"]).any()
    metric_names = [key for key in frame if key == "mae_Lab" or key.startswith(("de76_", "de00_"))]
    full = frame.loc[frame.model.eq("cspnet")].set_index("training_seed")
    critical = t.ppf(0.975, df=len(SEEDS) - 1)

    def statistics(values):
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        half = float(critical * sd / np.sqrt(len(values)))
        return {"mean": mean, "sample_sd": sd, "ci95_low": mean - half, "ci95_high": mean + half}

    summary, paired_rows, paired_summary = [], [], []
    for variant, label in VARIANTS.items():
        group = frame.loc[frame.model.eq(variant)].set_index("training_seed")
        assert group.index.tolist() == list(SEEDS)
        for metric in metric_names:
            summary.append({"model": variant, "model_display": label, "metric": metric,
                            "n_seeds": len(SEEDS), "n_test": SIZES["test"], **statistics(group[metric])})
            if variant == "cspnet":
                continue
            delta = group[metric] - full[metric]
            paired_rows.extend({"model": variant, "training_seed": seed, "metric": metric,
                                "full_value": full.loc[seed, metric], "ablation_value": group.loc[seed, metric],
                                "ablation_minus_full": value} for seed, value in delta.items())
            paired_summary.append({"model": variant, "metric": metric, "n_seeds": len(SEEDS),
                                   **statistics(delta)})
    table_dir = report / "tables"
    table_dir.mkdir()
    write_csv(table_dir / "per_seed_metrics.csv", rows)
    write_csv(table_dir / "summary_both_metrics.csv", summary)
    write_csv(table_dir / "paired_seed_differences.csv", paired_rows)
    write_csv(table_dir / "paired_difference_summary.csv", paired_summary)
    predictions = pd.concat(frames, ignore_index=True)
    assert len(predictions) == len(frame) * SIZES["test"]
    assert not predictions.duplicated(["model", "training_seed", "sample_id"]).any()
    write_csv(report / "aligned_test_predictions.csv", predictions)
    values = {(row["model"], row["metric"]): row for row in summary}
    lines = ["# CSP-Net 五种子输入消融", "",
             "训练种子为 17、31、42、54、94，划分种子为 42，训练、验证和测试集分别为 628、134 和 134 个样本。",
             "三项消融各从头训练 5 次。完整 CSP-Net 使用同种子的 5 组已有结果。",
             "每项指标先逐种子计算，再汇总为均值 ± 样本标准差。P95 为第 95 百分位，<5 为色差严格小于 5 的样本百分比。", ""]
    for prefix, title in (("de76", "CIE 1976（ΔE76）"), ("de00", "CIEDE2000（ΔE00）")):
        lines.extend([f"## {title}", "", "| Input configuration | Mean ↓ | Median ↓ | P95 ↓ | <5 (%) ↑ |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for variant, label in VARIANTS.items():
            cells = [values[variant, f"{prefix}_{stat}"] for stat in ("mean", "median", "p95", "lt5_percent")]
            lines.append("| " + " | ".join([label, *(f'{r["mean"]:.4f} ± {r["sample_sd"]:.4f}' for r in cells)]) + " |")
        lines.append("")
    lines.extend(["## 相对完整模型的平均色差变化", "",
                  "先按相同训练种子计算消融减完整模型的差值，再汇总。正值表示消融后的色差更大。百分比以完整模型的五种子平均色差为分母。", "",
                  "| Input configuration | Change in Mean ΔE76 | Change in Mean ΔE00 |",
                  "| --- | ---: | ---: |"])
    differences = {(row["model"], row["metric"]): row["mean"] for row in paired_summary}
    for variant in FEATURES:
        cells = []
        for metric in ("de76_mean", "de00_mean"):
            difference = differences[variant, metric]
            percent = 100 * difference / values["cspnet", metric]["mean"]
            cells.append(f"{difference:+.4f} ({percent:+.2f}%)")
        lines.append("| " + " | ".join([VARIANTS[variant], *cells]) + " |")
    lines.extend(["", "颜料属性消融移除一个二值指示变量。三项消融都保留 12 个颜料类别指示变量和 89 个反射率通道。",
                  "每个消融模型的输入由每种颜料 107 维减为 106 维，参数量由 128,067 减为 128,003。", "",
                  "[逐种子指标](tables/per_seed_metrics.csv) · [两种色差的汇总](tables/summary_both_metrics.csv) · "
                  "[逐种子配对差值](tables/paired_seed_differences.csv) · [差值和 95% t 区间](tables/paired_difference_summary.csv) · "
                  "[逐样本测试预测](aligned_test_predictions.csv)", ""])
    (report / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for checkpoints and logs.")
    parser.add_argument("--report", type=Path, required=True, help="Fresh directory for results and predictions.")
    command = parser.parse_args()
    output, report, reference = (path.resolve() for path in (command.output, command.report, command.reference))
    if output.exists() or report.exists() or output == report or output in report.parents or report in output.parents:
        parser.error("Choose two distinct new directories outside one another.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required to match the five-seed reference.")
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    environment = current_environment()
    protocol = read_json(reference / "protocol.json")
    assert tuple(protocol["training_seeds"]) == SEEDS and protocol["split_seed"] == 42
    assert protocol["train_val_test_sizes"] == list(SIZES.values())
    bundle = Path(protocol["archived_input_bundle"])
    manifest_hashes = read_json(bundle / "input_source_hashes.json")
    inputs = ["archived_training_table.csv", "rules_0.csv", "rules_1.csv", "split_manifest.csv"]
    frozen = [Path("inputs") / name for name in inputs]
    frozen.extend(Path(name) for name in manifest_hashes if name.startswith(("source/", "vendor/tqdm/")))
    protection = {bundle / path: manifest_hashes[path.as_posix()] for path in frozen}
    assert all(sha(path) == digest for path, digest in protection.items())
    assert manifest_hashes["inputs/archived_training_table.csv"] == protocol["data_sha256"]
    assert manifest_hashes["inputs/split_manifest.csv"] == protocol["split_manifest_sha256"]
    reference_dirs = {seed: reference / "runs" / f"seed_{seed}" for seed in SEEDS}
    for folder in reference_dirs.values():
        previous = read_json(folder / "environment.json")
        for key, value in environment.items():
            if key not in ("platform", "executable"):
                assert previous[key] == value, (folder, key, previous[key], value)
        status = read_json(folder / "status.json")
        assert status["status"] == "complete" and status["checkpoint_sha256"] == sha(folder / "best.pt")
        protection.update({folder / name: sha(folder / name) for name in REFERENCE_FILES})
    protection[reference / "protocol.json"] = sha(reference / "protocol.json")
    output.mkdir(parents=True)
    for path in frozen:
        destination = output / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / path, destination)
        assert sha(destination) == manifest_hashes[path.as_posix()]
    sys.path[:0] = [str(output / "source/src"), str(output / "vendor")]
    from color_mix import train as trainer

    write_json(output / "environment.json", environment)
    write_json(output / "status.json", {"status": "running", "completed_trainings": 0, "planned_trainings": 15})
    audit = {"training_seeds": list(SEEDS), "split_seed": 42, "split_sizes": SIZES,
             "data_sha256": protocol["data_sha256"], "split_manifest_sha256": protocol["split_manifest_sha256"],
             "feature_ablations": FEATURES, "reference": str(reference), "training_run": str(output),
             "training_script_sha256": sha(Path(__file__)),
             "frozen_input_and_source_sha256": {path.as_posix(): manifest_hashes[path.as_posix()] for path in frozen},
             "reference_artifact_sha256": {str(path.relative_to(reference)): digest
                                           for path, digest in protection.items() if path.is_relative_to(reference)},
             "checkpoint_selection": "Validation mean Delta E76 with original early stopping",
             "seed_aggregation": "Per-seed statistics, sample SD (ddof=1), Student t intervals across seeds"}
    write_json(output / "protocol.json", audit)
    manifest = read_csv(output / "inputs/split_manifest.csv")
    assert manifest.sample_id.is_unique
    full = {seed: torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
            for seed, folder in reference_dirs.items()}
    inputs_dir = output / "inputs"
    data_path = str(inputs_dir / "archived_training_table.csv")
    relocated = {"lab_csv": data_path, "train_csv": data_path, "rules_csv": str(inputs_dir / "rules_0.csv"),
                 "extra_rules_csv": [str(inputs_dir / "rules_1.csv")], "split_seed": 42}
    ordered_splits = trainer._load_record_splits(argparse.Namespace(**(full[42]["training_args"] | relocated)))[:3]
    records = dict(zip(SIZES, ordered_splits))
    for split, entries in records.items():
        assert len(entries) == SIZES[split]
        assert [r.label for r in entries] == manifest.loc[manifest.split.eq(split), "sample_id"].tolist()
    pairs = [{record.pair_key for record in entries} for entries in ordered_splits]
    assert all(not left & right for i, left in enumerate(pairs) for right in pairs[i + 1:])
    rows, frames = [], []
    completed = 0
    try:
        for seed in SEEDS:
            row, predictions = collect_run(reference_dirs[seed], "cspnet", seed, records, manifest,
                                           full[seed], full[seed]["training_args"])
            status = read_json(reference_dirs[seed] / "status.json")
            assert status["best_epoch"] == row["best_epoch"] and status["trained_epochs"] == row["trained_epochs"]
            rows.append(row)
            frames.append(predictions)
        print("Verified all five full CSP-Net reference checkpoints and predictions.", flush=True)
        for seed in SEEDS:
            for variant, feature in FEATURES.items():
                start = time.monotonic()
                folder = output / "runs" / variant / f"seed_{seed}"
                source_args = full[seed]["training_args"]
                args = source_args | relocated | {"output_dir": str(folder), "drop_input_feature": [feature]}
                print(f"Starting seed {seed}, {variant} ({completed + 1}/15).", flush=True)
                train_one(trainer, folder, args)
                row, predictions = collect_run(folder, variant, seed, records, manifest, full[seed], source_args)
                row["elapsed_seconds"] = time.monotonic() - start
                rows.append(row)
                frames.append(predictions)
                completed += 1
                write_json(folder / "completed.json", row)
                write_csv(output / "per_seed_metrics.csv", rows)
                write_json(output / "status.json", {"status": "running", "completed_trainings": completed,
                                                    "planned_trainings": 15})
                print(f"Verified seed {seed}, {variant}: mean ΔE76 {row['de76_mean']:.4f}, "
                      f"mean ΔE00 {row['de00_mean']:.4f}.", flush=True)
        assert all(sha(path) == digest for path, digest in protection.items())
        assert all(sha(output / path) == manifest_hashes[path.as_posix()] for path in frozen)
        report.mkdir(parents=True)
        summarize(report, rows, frames)
        write_json(report / "protocol.json", audit)
        shutil.copy2(output / "environment.json", report / "environment.json")
        shutil.copy2(output / "inputs/split_manifest.csv", report / "split_manifest.csv")
        verification = {"status": "complete", "new_trainings": completed, "existing_full_model_runs": len(SEEDS),
                        "train_only_scalers_verified": True, "validation_checkpoint_selection_replayed": True,
                        "checkpoint_inference_and_metrics_verified": True, "prediction_files_verified": 2 * len(rows),
                        "test_samples_per_run": SIZES["test"], "aligned_test_prediction_rows": len(rows) * SIZES["test"],
                        "source_and_reference_hashes_verified": True}
        write_json(report / "verification.json", verification)
        write_json(output / "status.json", verification | {"completed_trainings": completed, "planned_trainings": 15})
        print(f"Completed all {completed} trainings. Report: {report}", flush=True)
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "completed_trainings": completed,
                                            "planned_trainings": 15, "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
