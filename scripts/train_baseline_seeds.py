"""Train both learned baselines and evaluate three fixed rules on one CSP-Net split.

Uses frozen baseline training code, fresh initialization for each model/seed, and
validation-only checkpoint selection. Existing experiments are never overwritten.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import platform
import random
import runpy
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

PROJECT = Path(__file__).resolve().parents[1]
FORMAL = PROJECT / "experiments/formal/revision_round_20261116/comparison"
PHYSICAL = PROJECT / "experiments/physical/physical_baseline_km_20261116"
DEFAULT_REFERENCE = PROJECT / "experiments/new_runs/gpu_seeds_17_31_42_54_94_VLE7Wt"
DATA_SHA = "004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb"
LEARNED = ("optical_only_symmetric_mlp", "non_symmetric_concat_mlp")
NAMES = {
    "cielab_arithmetic_mean": "CIELAB mean",
    "optical_only_symmetric_mlp": "Optical-only symmetric MLP",
    "non_symmetric_concat_mlp": "Asymmetric-concatenation MLP",
    "simplified_km": "Simplified single-constant K–M",
    "reflectance_mean": "Reflectance mean",
    "cspnet": "CSP-Net",
}
METRICS = ("mae_Lab", "de76_mean", "de76_median", "de76_p95", "de76_lt5_percent",
           "de00_mean", "de00_median", "de00_p95", "de00_lt5_percent")
TRUE = ["true_L", "true_a", "true_b"]
PRED = ["pred_L", "pred_a", "pred_b"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def metrics(pred, true):
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    assert pred.shape == true.shape and pred.shape[1] == 3
    assert np.isfinite(pred).all() and np.isfinite(true).all()
    de76 = np.linalg.norm(pred - true, axis=1)
    with domain_range_scale("reference"):
        de00 = np.asarray(delta_E_CIE2000(true, pred, textiles=False), dtype=float)
    assert np.isfinite(de00).all() and (de00 >= 0).all()
    result = {"mae_Lab": float(np.abs(pred - true).mean())}
    for prefix, values in (("de76", de76), ("de00", de00)):
        result.update({prefix + "_mean": float(values.mean()),
                       prefix + "_median": float(np.median(values)),
                       prefix + "_p95": float(np.percentile(values, 95, method="linear")),
                       prefix + "_lt5_percent": float(100 * np.mean(values < 5))})
    return result, de76, de00


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def export(folder, name, seed, split, records, pred, checkpoint_hash=""):
    true = np.stack([r.target_lab for r in records]).astype(float)
    result, de76, de00 = metrics(pred, true)
    rows = [{"model": name, "training_seed": seed, "split_seed": 42, "split": split,
             "sample_id": r.label, "color_a": r.color_a, "color_b": r.color_b,
             "data_sha256": DATA_SHA, "checkpoint_sha256": checkpoint_hash,
             **dict(zip(TRUE, true[i].tolist())), **dict(zip(PRED, pred[i].tolist())),
             "de76": float(de76[i]), "de00": float(de00[i])} for i, r in enumerate(records)]
    path = folder / f"predictions_{split}.csv"
    write_csv(path, rows)
    saved = read_csv(path)
    np.testing.assert_array_equal(saved[PRED].to_numpy(), pred)
    recalculated, _, _ = metrics(saved[PRED], saved[TRUE])
    np.testing.assert_allclose([recalculated[k] for k in METRICS], [result[k] for k in METRICS], rtol=0, atol=1e-12)
    return result


def infer(model, records, scaler, builder, module, options, device):
    loader = torch.utils.data.DataLoader(module["PairDataset"](records, scaler, builder),
                                         batch_size=options["batch_size"], shuffle=False)
    model.eval()
    with torch.no_grad():
        return np.concatenate([scaler.inverse_transform(model(x.to(device)).cpu().numpy())
                               for x, _, _ in loader]).astype(float)


def check_selection(result, options):
    best, epoch, stale = float("inf"), 0, 0
    history = result["history"]
    for index, row in enumerate(history):
        if row["val_delta_e76_mean"] < best - options["min_delta"]:
            best, epoch, stale = row["val_delta_e76_mean"], row["epoch"], 0
        else:
            stale += 1
        assert stale < options["patience"] or index == len(history) - 1
    assert result["best_epoch"] == epoch and result["trained_epochs"] == len(history)
    assert len(history) <= options["epochs"]
    assert len(history) == options["epochs"] or stale == options["patience"]
    return best


def train_one(output, name, seed, module, splits, encoder, scaler, options, env, event):
    from color_mix.features import StandardScaler

    folder = output / "runs" / name / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    train, val, test = splits
    module["set_seed"](seed)
    torch.save(rng_state(), folder / "rng_before_model_initialization.pt")
    optical_scaler = None
    if name == LEARNED[0]:
        placeholder = StandardScaler(mean=np.zeros(92, np.float32), std=np.ones(92, np.float32))
        builder = module["OpticalInputBuilder"](encoder, placeholder)
        optical_scaler = module["fit_optical_scaler"](train, builder)
        builder.scaler = optical_scaler
        cls = module["OpticalOnlySymmetricMLP"]
    else:
        builder = module["FullConcatInputBuilder"](encoder)
        cls = module["NonSymmetricConcatMLP"]
    kwargs = {"feature_dim": builder.feature_dim, "hidden_dim": options["hidden_dim"], "dropout": options["dropout"]}
    if optical_scaler is not None:
        kwargs["embedding_dim"] = options["embedding_dim"]
    model = cls(**kwargs)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(initial, folder / "initial_model_state.pt")
    initial_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in initial.values())).hexdigest()
    write_json(folder / "config.json", {"model": name, "training_seed": seed, "split_seed": 42,
               "train_options": options, "model_kwargs": kwargs, "environment": env,
               "initialization": "fresh independent seed; no pretrained weights", "data_sha256": DATA_SHA})
    trainer = module["train_baseline_model"]
    original_evaluate = trainer.__globals__["evaluate_model"]
    calls = 0

    def observed_evaluate(*args, **kw):
        nonlocal calls
        result = original_evaluate(*args, **kw)
        calls += 1
        if calls == 1 or calls % 25 == 0:
            event("validation_progress", model=name, training_seed=seed, evaluation=calls,
                  validation_mean_de76=result["delta_e76_mean"])
        return result

    event("training_started", model=name, training_seed=seed)
    started = time.monotonic()
    trainer.__globals__["evaluate_model"] = observed_evaluate
    try:
        result = trainer(name, model, train, val, test, scaler, builder, options, torch.device("cuda"))
    finally:
        trainer.__globals__["evaluate_model"] = original_evaluate
    torch.save(rng_state(), folder / "rng_after_training.pt")
    best = check_selection(result, options)
    checkpoint = {"model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                  "model_class": cls.__name__, "model_kwargs": kwargs, "model_name": name,
                  "training_seed": seed, "split_seed": 42, "data_sha256": DATA_SHA,
                  "split_sizes": {"train": 628, "val": 134, "test": 134},
                  "encoder": encoder.to_dict(), "target_scaler": scaler.to_dict(),
                  "optical_scaler": optical_scaler.to_dict() if optical_scaler is not None else None,
                  "best_epoch": result["best_epoch"], "trained_epochs": len(result["history"]),
                  "best_val_delta_e76": best, "train_options": options, "environment": env,
                  "selection_metric": "validation mean Delta E76; min_delta=0.0001"}
    torch.save(checkpoint, folder / "best.pt")
    write_json(folder / "original_function_result.json", result)
    write_csv(folder / "training_history.csv", result["history"])
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    restored = module[saved["model_class"]](**saved["model_kwargs"])
    restored.load_state_dict(saved["model_state"], strict=True)
    restored.to("cuda")
    checkpoint_hash = sha(folder / "best.pt")
    summaries = {}
    for split, records in (("val", val), ("test", test)):
        prediction = infer(restored, records, scaler, builder, module, options, "cuda")
        np.testing.assert_array_equal(prediction, infer(model, records, scaler, builder, module, options, "cuda"))
        summaries[split] = export(folder, name, seed, split, records, prediction, checkpoint_hash)
        np.testing.assert_allclose(summaries[split]["de76_mean"], result[split]["delta_e76_mean"], rtol=0, atol=5e-6)
    row = {"model": name, "training_seed": seed, "split_seed": 42, "n_test": len(test),
           "deterministic": False, "best_epoch": result["best_epoch"], "trained_epochs": len(result["history"]),
           "parameters": sum(p.numel() for p in model.parameters()), "initial_parameters_sha256": initial_hash,
           "checkpoint": str((folder / "best.pt").relative_to(output)), "checkpoint_sha256": checkpoint_hash,
           "seconds": time.monotonic() - started, **summaries["test"]}
    write_json(folder / "completed.json", {"row": row, "validation_metrics": summaries["val"],
               "checkpoint_reload_exact": True, "selection_replay_verified": True})
    event("training_finished", model=name, training_seed=seed, best_epoch=row["best_epoch"],
          trained_epochs=row["trained_epochs"], de76_mean=row["de76_mean"], de00_mean=row["de00_mean"])
    return row


def deterministic_rules(output, splits, encoder):
    from color_mix.spectrum_lab import reflectance_to_lab

    source = output / "source_snapshot/km_baseline.py"
    functions = {"validate_reflectance", "km_transform", "km_inverse", "mix_km", "mix_reflectance_mean"}
    selected = [n for n in ast.parse(source.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name in functions]
    assert len(selected) == len(functions)
    namespace = {"np": np, "EPSILON": 1e-8}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    frame = read_csv(output / "inputs/archived_training_table.csv")
    singles = frame[~frame.Label.str.contains("+", regex=False)].set_index("Label")
    wavelengths = np.arange(360, 781)
    spectra = singles[[f"{w}nm_reflectance" for w in wavelengths]].to_numpy(float)
    spectra /= singles[[f"{w}nm_baseline" for w in wavelengths]].to_numpy(float)
    namespace["validate_reflectance"](spectra)
    lookup = dict(zip(singles.index, spectra))
    lab_lookup = encoder.lab_by_code
    rows, warning_messages = [], set()
    for name, function in (("cielab_arithmetic_mean", None), ("simplified_km", "mix_km"),
                           ("reflectance_mean", "mix_reflectance_mean")):
        folder = output / "deterministic" / name
        folder.mkdir(parents=True)
        for split, records in zip(("train", "val", "test"), splits):
            if split == "train":
                continue
            if function is None:
                pred = np.stack([(np.asarray(lab_lookup[r.color_a], np.float32)
                                  + np.asarray(lab_lookup[r.color_b], np.float32)) * 0.5 for r in records]).astype(float)
            else:
                mixed = np.stack([namespace[function](lookup[r.color_a], lookup[r.color_b]) for r in records])
                with warnings.catch_warnings(record=True) as caught, domain_range_scale("reference"):
                    pred = np.stack([reflectance_to_lab(wavelengths, values, illuminant="D65",
                                     observer="CIE 1931 2 Degree Standard Observer", smooth=False) for values in mixed])
                warning_messages.update(str(w.message) for w in caught)
                np.savez_compressed(folder / f"spectra_{split}.npz", sample_ids=[r.label for r in records],
                                    wavelengths=wavelengths, reflectance=mixed)
            result = export(folder, name, None, split, records, pred)
            if split == "test":
                rows.append({"model": name, "training_seed": None, "split_seed": 42,
                             "n_test": len(records), "deterministic": True, "parameters": 0, **result})
        write_json(folder / "completed.json", {"model": name, "training_calls": 0,
                   "policy": "one deterministic evaluation; training-seed SD is inapplicable"})
    write_json(output / "spectral_conversion_warnings.json", sorted(warning_messages))
    return rows


def summarize(output, rows, seeds):
    summary, wide = [], []
    for name in NAMES:
        part = [r for r in rows if r["model"] == name]
        fixed = bool(part[0]["deterministic"])
        assert len(part) == (1 if fixed else len(seeds))
        if not fixed:
            assert [r["training_seed"] for r in part] == seeds
        display = {"model": name, "model_display": NAMES[name], "n_seeds": 0 if fixed else len(seeds), "n_test": 134}
        for key in METRICS:
            values = np.array([r[key] for r in part])
            mean = float(values.mean())
            sd = None if fixed else float(values.std(ddof=1))
            summary.append({"model": name, "metric": key, "mean": mean, "sample_sd": sd,
                            "n_seeds": 0 if fixed else len(seeds), "n_test": 134, "deterministic": fixed})
            display[key] = mean
            display[key + "_sd"] = sd
        wide.append(display)
    write_csv(output / "summary_both_metrics.csv", summary)
    write_csv(output / "baseline_comparison.csv", wide)
    lines = ["# Baseline：17、31、42、54、94", "", "划分 seed=42；训练/验证/测试=628/134/134；RTX 4090 CUDA。",
             "学习型 baseline 每个种子从头训练；验证集平均 ΔE76 选模；每种统计量先按种子计算，再求均值 ± 样本 SD（ddof=1）。",
             "三种确定性方法各计算一次，训练种子 SD 不适用。CSP-Net 使用本轮已完成的五种子 checkpoint 和预测。", ""]
    for prefix, title in (("de76", "CIE 1976（ΔE*ab）"), ("de00", "CIEDE2000（ΔE00）")):
        lines += ["## " + title, "", "| 方法 | Mean | Median | P95 | <5 (%) |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for row in wide:
            cells = []
            for suffix in ("mean", "median", "p95", "lt5_percent"):
                key = prefix + "_" + suffix
                cells.append(f'{row[key]:.4f}' + (f' ± {row[key + "_sd"]:.4f}' if row["n_seeds"] else ""))
            lines.append("| " + " | ".join([row["model_display"], *cells]) + " |")
        lines.append("")
    lines += ["复现入口：`scripts/train_baseline_seeds.py`。配置见 `protocol.json`；每次选择新的输出目录。",
              "`per_seed_metrics.csv` 含 10 次新训练和 3 次确定性计算；`comparison_per_seed_metrics.csv` 另含 5 组 CSP-Net 结果。",
              "逐样本预测、权重、初始参数、RNG、训练历史和选模核验保存在对应 `runs/`、`deterministic/`、`reference/` 目录。", ""]
    (output / "baseline_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    paired = []
    reference = {r["training_seed"]: r for r in rows if r["model"] == "cspnet"}
    for row in rows:
        if row["model"] in LEARNED:
            paired.append({"baseline": row["model"], "training_seed": row["training_seed"],
                           **{key + "_cspnet_minus_baseline": reference[row["training_seed"]][key] - row[key]
                              for key in METRICS}})
    write_csv(output / "paired_seed_differences.csv", paired)
    return wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 31, 42, 54, 94])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if len(args.seeds) != 5 or len(set(args.seeds)) != 5:
        parser.error("Exactly five distinct training seeds are required.")
    reference, output = args.reference.resolve(), args.output.resolve()
    if output.exists():
        parser.error("Choose a fresh output directory; existing results are preserved.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required to match this reference; no CPU fallback.")
    reference_protocol = read_json(reference / "protocol.json")
    assert reference_protocol["training_seeds"] == args.seeds
    bundle = Path(reference_protocol["archived_input_bundle"])
    source_paths = [p for p in (bundle / "source").rglob("*.py")]
    baseline_source = FORMAL / "source_snapshot/archive_project/scripts/evaluate_baselines.py"
    km_source = PHYSICAL / "src/km_baseline.py"
    protected = {str(p): sha(p) for p in [*source_paths, baseline_source, km_source,
                 *[p for p in (bundle / "inputs").iterdir() if p.is_file()],
                 *[p for p in reference.rglob("*") if p.is_file()]]}
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    env = {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(),
           "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "pandas", "colour-science", "scipy")},
           "torch": torch.__version__, "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu_name": torch.cuda.get_device_name(0), "device_requested": "cuda", "threads": torch.get_num_threads(),
           "interop_threads": torch.get_num_interop_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
           "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
           "float32_matmul_precision": torch.get_float32_matmul_precision()}
    for seed in args.seeds:
        previous = read_json(reference / f"runs/seed_{seed}/environment.json")
        for key in ("python", "torch", "cuda_build", "cudnn", "gpu_name", "device_requested", "threads", "interop_threads",
                    "deterministic_algorithms", "cudnn_deterministic", "cudnn_benchmark", "cuda_matmul_allow_tf32",
                    "cudnn_allow_tf32", "float32_matmul_precision"):
            assert previous[key] == env[key], (seed, key, previous[key], env[key])
        for package, version in env["packages"].items():
            assert previous["packages"][package] == version, (seed, package, version)
    output.mkdir(parents=True)
    (output / "inputs").mkdir()
    shutil.copytree(bundle / "source", output / "source_snapshot", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (output / "source_snapshot/scripts").mkdir(exist_ok=True)
    shutil.copy2(baseline_source, output / "source_snapshot/scripts/evaluate_baselines.py")
    shutil.copy2(km_source, output / "source_snapshot/km_baseline.py")
    shutil.copy2(__file__, output / "train_baseline_seeds.py")
    for filename in ("archived_training_table.csv", "rules_0.csv", "rules_1.csv", "split_manifest.csv",
                     "previous_baseline_protocol.json", "ciede2000_reference_data.txt"):
        shutil.copy2(bundle / "inputs" / filename, output / "inputs" / filename)
    write_json(output / "environment.json", env)
    write_json(output / "protected_sources.json", protected)
    sys.path.insert(0, str(output / "source_snapshot/src"))
    module = runpy.run_path(str(output / "source_snapshot/scripts/evaluate_baselines.py"))
    from color_mix.data import build_feature_encoder
    from color_mix.features import StandardScaler

    inputs = output / "inputs"
    assert sha(inputs / "archived_training_table.csv") == DATA_SHA == reference_protocol["data_sha256"]
    assert sha(inputs / "split_manifest.csv") == reference_protocol["split_manifest_sha256"]
    previous = read_json(inputs / "previous_baseline_protocol.json")
    cfg = previous["formal_config"].copy()
    cfg.update(lab_csv=str(inputs / "archived_training_table.csv"), train_csv=str(inputs / "archived_training_table.csv"),
               rules_csv=str(inputs / "rules_0.csv"), extra_rules_csv=[str(inputs / "rules_1.csv")], split_seed=42)
    train, val, test, tables = module["load_record_splits"](cfg)
    splits = (train, val, test)
    assert [len(p) for p in splits] == [628, 134, 134]
    manifest = read_csv(inputs / "split_manifest.csv")
    pair_sets = [{r.pair_key for r in part} for part in splits]
    assert not any(pair_sets[i] & pair_sets[j] for i in range(3) for j in range(i))
    for split, records in zip(("train", "val", "test"), splits):
        assert manifest.loc[manifest.split.eq(split), "sample_id"].tolist() == [r.label for r in records]
    encoder = build_feature_encoder(tables, module["existing_rule_paths"](cfg), train_records=train,
                                   use_spectrum=True, use_lab_features=True, spectrum_min=340, spectrum_max=780,
                                   spectrum_step=5, drop_input_features=[], spectrum_feature_mode="reflectance")
    scaler = StandardScaler.fit(np.stack([r.target_lab for r in train]))
    assert encoder.numeric_dim == 107
    options = previous["train_options"]
    cases = np.loadtxt(inputs / "ciede2000_reference_data.txt")
    with domain_range_scale("reference"):
        np.testing.assert_allclose(delta_E_CIE2000(cases[:, :3], cases[:, 3:6], textiles=False), cases[:, 6], rtol=0, atol=5e-5)
    reference_rows = []
    for seed in args.seeds:
        folder = reference / f"runs/seed_{seed}"
        status = read_json(folder / "status.json")
        assert status["status"] == "complete" and status["checkpoint_sha256"] == sha(folder / "best.pt")
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        assert checkpoint["training_args"]["seed"] == seed
        for key in ("mean", "std"):
            np.testing.assert_array_equal(getattr(scaler, key), checkpoint["target_scaler"][key])
            np.testing.assert_array_equal(getattr(encoder.numeric_scaler, key), checkpoint["encoder"]["numeric_scaler"][key])
        for key in ("epochs", "batch_size", "lr", "weight_decay", "dropout", "patience", "min_delta", "grad_clip", "loss_fn"):
            assert checkpoint["training_args"][key] == options[key], (seed, key)
        saved = read_csv(folder / "predictions_test.csv")
        assert saved.sample_id.tolist() == [r.label for r in test]
        np.testing.assert_array_equal(saved[TRUE].to_numpy(), np.stack([r.target_lab for r in test]))
        result, de76, de00 = metrics(saved[PRED], saved[TRUE])
        np.testing.assert_allclose(saved.de76, de76, rtol=0, atol=1e-12)
        np.testing.assert_allclose(saved.de00, de00, rtol=0, atol=1e-12)
        reference_rows.append({"model": "cspnet", "training_seed": seed, "split_seed": 42, "n_test": 134,
                               "deterministic": False, "parameters": 128067, "best_epoch": status["best_epoch"],
                               "trained_epochs": status["trained_epochs"], **result})
        destination = output / "reference/cspnet" / f"seed_{seed}"
        destination.mkdir(parents=True)
        for filename in ("best.pt", "predictions_test.csv", "predictions_val.csv", "status.json", "environment.json"):
            shutil.copy2(folder / filename, destination / filename)
    write_json(output / "protocol.json", {"training_seeds": args.seeds, "split_seed": 42, "split_sizes": [628, 134, 134],
               "data_sha256": DATA_SHA, "reference": str(reference), "train_options": options, "resolved_data_config": cfg,
               "learned_baselines": list(LEARNED), "planned_new_trainings": 10, "deterministic_evaluations": 3,
               "seed_policy": "reset Python, NumPy, torch CPU/CUDA before EACH model initialization",
               "checkpoint_selection": "validation mean Delta E76 only; original early stopping and min_delta",
               "aggregation": "per-seed statistics then mean and sample SD ddof=1; deterministic SD inapplicable",
               "environment_matches_reference": True, "script_sha256": sha(__file__)})
    frozen = {str(p.relative_to(output)): sha(p) for root in (output / "inputs", output / "source_snapshot", output / "reference")
              for p in root.rglob("*") if p.is_file()}
    write_json(output / "input_source_reference_hashes.json", frozen)
    if args.validate_only:
        write_json(output / "status.json", {"status": "validated", "completed_trainings": 0})
        print("Preflight passed; no training performed.", flush=True)
        return
    started = time.monotonic()

    def event(kind, **values):
        row = {"event": kind, "elapsed_seconds": round(time.monotonic() - started, 2), **values}
        with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    rows = []
    try:
        for seed in args.seeds:
            for name in LEARNED:
                rows.append(train_one(output, name, seed, module, splits, encoder, scaler, options, env, event))
                write_csv(output / "per_seed_metrics.csv", rows)
                write_json(output / "status.json", {"status": "running", "completed_trainings": len(rows), "planned_trainings": 10})
        rows.extend(deterministic_rules(output, splits, encoder))
        write_csv(output / "per_seed_metrics.csv", rows)
        for name in LEARNED:
            assert len({r["initial_parameters_sha256"] for r in rows if r["model"] == name}) == len(args.seeds)
        comparison = rows + reference_rows
        write_csv(output / "comparison_per_seed_metrics.csv", comparison)
        wide = summarize(output, comparison, args.seeds)
        assert all(sha(path) == digest for path, digest in protected.items())
        assert all(sha(output / path) == digest for path, digest in frozen.items())
        write_json(output / "verification.json", {"training_seeds": args.seeds, "new_learned_trainings": 10,
                   "deterministic_evaluations": 3, "reference_cspnet_runs": 5, "test_ids_and_targets_identical": True,
                   "train_only_scalers_verified": True, "distinct_initial_weights": True, "checkpoint_reload_exact": True,
                   "validation_selection_replayed": True, "ciede2000_reference_cases": len(cases),
                   "per_seed_aggregation_not_pooled": True, "original_sources_unchanged": True,
                   "frozen_inputs_sources_and_reference_unchanged": True, "environment_matches_reference": True})
        write_json(output / "status.json", {"status": "complete", "completed_trainings": 10, "planned_trainings": 10,
                   "deterministic_evaluations": 3, "elapsed_seconds": time.monotonic() - started})
        event("all_completed", completed_trainings=10, deterministic_evaluations=3)
        print(pd.DataFrame(wide)[["model_display", "de76_mean", "de76_mean_sd", "de00_mean", "de00_mean_sd"]].to_string(index=False))
        print("Saved:", output, flush=True)
    except BaseException as exc:
        write_json(output / "status.json", {"status": "failed", "completed_trainings": len(rows), "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
