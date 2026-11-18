"""Fixed-split independent-seed evaluation using unmodified archived trainers.

Run with the workspace .venv Python and -B. No original artifact is overwritten.
Only the three learned models are repeated. Test data never select checkpoints.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import platform
import random
import runpy
import shutil
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import colour
import numpy as np
import pandas as pd
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
WORKSPACE = PROJECT
ARCHIVE = WORKSPACE / "archive/reproduction/color-dataset_reproduce_520_currentcode_olddata"
PREVIOUS = PROJECT / "reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b"
DATA_SHA = "004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb"
MODELS = ("cspnet", "optical_only_symmetric_mlp", "non_symmetric_concat_mlp")
NAMES = {"cspnet": "CSP-Net", "optical_only_symmetric_mlp": "Optical-only symmetric MLP",
         "non_symmetric_concat_mlp": "Asymmetric-concatenation MLP", "cielab_arithmetic_mean": "CIELAB-mean"}
METRICS = ("mae_Lab", "de76_mean", "de76_median", "de76_p95", "de76_lt5_percent",
           "de00_mean", "de00_median", "de00_p95", "de00_lt5_percent")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(safe(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    # Explicit round-trip precision; imported analysis libraries may set a
    # process-wide pandas float formatter intended only for presentation.
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def rng_state():
    ns = np.random.get_state()
    return {"python": random.getstate(), "numpy": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def numerical_metrics(pred, true):
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    de76 = np.linalg.norm(pred-true, axis=1)
    with domain_range_scale("reference"):
        de00 = np.asarray(delta_E_CIE2000(true, pred, textiles=False), np.float64)
    assert np.isfinite(pred).all() and np.isfinite(de00).all() and (de00 >= 0).all()
    result = {"mae_Lab": float(np.abs(pred-true).mean())}
    for name, values in (("de76", de76), ("de00", de00)):
        result.update({f"{name}_mean": float(values.mean()), f"{name}_median": float(np.median(values)),
                       f"{name}_p95": float(np.percentile(values, 95, method="linear")),
                       f"{name}_lt5_percent": float(100*np.mean(values < 5))})
    return result, de76, de00


def protect_originals():
    paths = set()
    for root in (PROJECT, ARCHIVE):
        for sub in ("src", "scripts", "data", "outputs", "data_process", "data_image", "data_design", "data_analysis"):
            if (root/sub).exists():
                paths.update(p for p in (root/sub).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for sub in ("baseline_repro_ciede2000", "color_difference_comparison"):
        paths.update(p for p in (PROJECT/"reviewer_analysis"/sub).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {p.relative_to(WORKSPACE).as_posix(): sha(p) for p in sorted(paths)}


def audit_history(out, formal):
    rows = []
    for family in ("cpu_seed_sweep", "cpu_tune_pair256_seeds", "cpu_fixedsplit_pair256_seeds"):
        for p in sorted((ARCHIVE/"outputs"/family).glob("seed_*/best.pt")):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            a = ck["training_args"]
            rows.append({"checkpoint": p.relative_to(WORKSPACE).as_posix(), "sha256": sha(p),
                         "training_seed": a["seed"], "split_seed": a["seed"] if a.get("split_seed") is None else a["split_seed"],
                         "pair_hidden_dim": ck["model_config"]["pair_hidden_dim"], "device_argument": a["device"],
                         "best_epoch": ck["best_epoch"]})
    write_csv(out/"historical_checkpoint_inventory.csv", rows)
    write_json(out/"audit_evidence.json", {"historical_runs": rows,
        "formal_checkpoint_sha256": sha(PROJECT/"outputs/aaa_final/best.pt"),
        "formal_training_args": formal["training_args"], "formal_model_config": formal["model_config"],
        "baseline_formal_seed": read_json(PROJECT/"outputs/baselines_aaa_final/baseline_comparison.json")["config"],
        "historical_csv": {"file": "color-dataset/outputs/seed_sweep_flat_lab_results.csv", "seeds": list(range(10)),
                           "original_linked_run_directories_present": False, "full_configuration_verified": False},
        "existing_bootstrap": {"source": "color-dataset/data_process/16_CSP-Net分组误差与颜料响应分析.py:33,176,199",
                               "split": "validation", "resampling_seed": 20260715, "iterations": 10000,
                               "unit": "samples within MM/MP/PP, single checkpoint; not training seeds"}})
    (out/"SOURCE_AND_HISTORY_AUDIT.md").write_text("""# 源码与历史实验审计

本报告先于新训练生成。历史 checkpoint 字段已读取，详见 historical_checkpoint_inventory.csv 和 audit_evidence.json。

1. 正式 CSP-Net 为 seed=42、split_seed=None（有效划分42），pair_hidden_dim=128。
2. 归档 cpu_seed_sweep/seed_0–3 有完整权重：pair_hidden_dim=128，但训练和划分 seed 一起改变。
3. cpu_tune_pair256_seeds/seed_0–3 同时改变 seed 和划分，pair_hidden_dim=256。
4. cpu_fixedsplit_pair256_seeds/seed_0–3 固定划分42，但 pair_hidden_dim=256，不能代替正式128维配置。
5. outputs/seed_sweep_flat_lab_results.csv 记录0–9，但其所列运行目录缺失，完整配置未证实；不能将该表与另一批0–3结果混合。
6. 正式 baseline、smoke、50轮检查及已有复现均为seed=42；未找到不同 seed 的学习型 baseline 记录。
7. 主项目及归档 aaa_final 相同哈希的权重是副本；同 seed 复现不计为新增独立 seed。
8. group_bootstrap_ci.csv 来自正式 checkpoint 的验证集 MM/MP/PP 组内样本重采样；不是训练 seed 的SD或CI。

## 源码证据（工作区相对路径和原始行号）

- color-dataset/src/color_mix/train.py:20–24：Python、NumPy、PyTorch CPU/CUDA seed；419–438：split_seed 回退；502：训练入口设seed。
- 同文件626–631：AdamW、ReduceLROnPlateau和MSE；683–708：仅验证平均ΔE76及min_delta选权重；713–717：早停和恢复最佳权重；810：保存training_args。
- color-dataset/src/color_mix/data.py:34–35,336–370：无序状态对分组、局部random.Random(seed)划分；不按训练随机状态隐式重划分。
- color-dataset_reproduce_520_currentcode_olddata/scripts/evaluate_baselines.py:358–463：原baseline训练、验证选择、恢复best_state和最终测试。
- 同文件601,646–680：只在整个main开始设seed一次，先optical、后concatenation。本次在每个模型初始化前独立设seed，是明确记录的seed控制变化。
- color-dataset/outputs/baselines_aaa_final/baseline_comparison.json:20–26,99–101,1633–1635：正式seed、划分、best/trained epochs。
- color-dataset/outputs/aaa_final/metrics.json:2–26：正式best epoch=69、628/134/134及测试指标。
- color-dataset/reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b/protocol.json:60–64：归档数据哈希、原baseline顺序seed协议。
- color-dataset/data_process/16_CSP-Net分组误差与颜料响应分析.py:33–36,57–59,176–218：验证集及bootstrap对象。

二进制 best.pt 没有文本行号；证据字段为 training_args、model_config、best_epoch、target_scaler。上述保存源码说明这些字段来源。

## 新实验预先固定协议

5个training seeds：0、1、2、3、42；split_seed固定42，归档数据固定，628/134/134。三种模型都新训练，CPU相同环境。
每个模型初始化前重设Python/NumPy/PyTorch seed并保存状态；不启用原协议没有启用的确定性算法。
架构和原训练函数不改；原始源码按字节复制到source_snapshot，原数据和正式结果按哈希保护。
最大300轮、batch64、AdamW lr0.002/wd0.001、dropout0.02、clip5、MSE；scheduler factor0.5/patience20；early-stop80/min_delta0.0001。
仅验证平均ΔE76选择best checkpoint。测试仅在权重选择结束后评价，不按测试或ΔE00筛选seed/模型。
CIELAB-mean是(Lab_A+Lab_B)/2的确定性规则，只计算一次。

## 统计方法（预先固定）

每个seed的134个测试预测先单独算9项指标，再对5个seed的指标算mean、sample SD(ddof=1)。
MAE_Lab为所有样本三个Lab坐标绝对误差的平均；两种色差均由同一组反标准化预测Lab与真实Lab计算。
百分比使用未舍入误差严格<5；P95采用NumPy线性插值。CIEDE2000使用kL=kC=kH=1。
95%CI = seed均值 ± t(0.975,n−1)×SD/√n，为训练seed层面均值的t区间；n=5、df=4，近似区间，未覆盖测试样本抽样、数据划分或跨环境不确定性。
不合并各seed的逐样本预测来计算SD。可选配对差异只按同一seed逐项相减再汇总，不计算显著性p值；CI不做多重比较校正。
""", encoding="utf-8")


def prepare(out, seeds, threads):
    protected = protect_originals()
    write_json(out/"protected_original_files_sha256.json", protected)
    source = out/"source_snapshot/archive_project"
    shutil.copytree(ARCHIVE/"src/color_mix", source/"src/color_mix", ignore=shutil.ignore_patterns("__pycache__"))
    (source/"scripts").mkdir(parents=True)
    shutil.copy2(ARCHIVE/"scripts/evaluate_baselines.py", source/"scripts/evaluate_baselines.py")
    shutil.copy2(__file__, out/"run_multiseed_driver.py")
    inputs = out/"inputs"
    inputs.mkdir()
    for p in (PREVIOUS/"inputs").iterdir():
        if p.is_file():
            shutil.copy2(p, inputs/p.name)
    for name in ("optical_only_symmetric_mlp", "non_symmetric_concat_mlp"):
        shutil.copy2(PREVIOUS/name/"per_sample_test.csv", inputs/f"previous_{name}_test.csv")
    shutil.copy2(PROJECT/"outputs/aaa_final/metrics.json", inputs/"formal_cspnet_metrics.json")
    shutil.copy2(PREVIOUS/"protocol.json", inputs/"previous_baseline_protocol.json")
    shutil.copy2(PREVIOUS/"split_manifest.csv", out/"split_manifest.csv")
    formal = torch.load(inputs/"formal_cspnet_reference.pt", map_location="cpu", weights_only=False)
    assert sha(inputs/"archived_training_table.csv") == DATA_SHA
    assert sha(inputs/"formal_cspnet_reference.pt") == sha(PROJECT/"outputs/aaa_final/best.pt")
    audit_history(out, formal)
    sys.path.insert(0, str(source/"src"))
    module = runpy.run_path(str(source/"scripts/evaluate_baselines.py"))
    from color_mix import train as trainer
    from color_mix.data import build_feature_encoder
    from color_mix.features import StandardScaler
    old_protocol = read_json(inputs/"previous_baseline_protocol.json")
    cfg = old_protocol["formal_config"].copy()
    cfg.update(lab_csv=str(inputs/"archived_training_table.csv"), train_csv=str(inputs/"archived_training_table.csv"),
               rules_csv=str(inputs/"rules_0.csv"), extra_rules_csv=[str(inputs/"rules_1.csv")], split_seed=42)
    train, val, test, tables = module["load_record_splits"](cfg)
    assert [len(train), len(val), len(test)] == [628, 134, 134]
    manifests = pd.read_csv(out/"split_manifest.csv", encoding="utf-8-sig")
    for name, records in (("train", train), ("val", val), ("test", test)):
        assert manifests.loc[manifests.split.eq(name), "sample_id"].tolist() == [r.label for r in records]
    sets = [{r.pair_key for r in records} for records in (train, val, test)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    encoder = build_feature_encoder(tables, module["existing_rule_paths"](cfg), train_records=train,
        use_spectrum=True, use_lab_features=True, spectrum_min=340, spectrum_max=780, spectrum_step=5,
        drop_input_features=[], spectrum_feature_mode="reflectance")
    scaler = StandardScaler.fit(np.stack([r.target_lab for r in train]))
    for key in ("mean", "std"):
        np.testing.assert_array_equal(getattr(scaler, key), formal["target_scaler"][key])
        np.testing.assert_array_equal(getattr(encoder.numeric_scaler, key), formal["encoder"]["numeric_scaler"][key])
    for split, records in (("val", val), ("test", test)):
        saved = pd.read_csv(inputs/f"formal_cspnet_{split}_predictions.csv", encoding="utf-8-sig", float_precision="round_trip").set_index("label")
        assert set(saved.index) == {r.label for r in records}
        np.testing.assert_array_equal(np.stack([r.target_lab for r in records]), saved.loc[[r.label for r in records], ["true_L", "true_a", "true_b"]])
    reference = np.loadtxt(inputs/"ciede2000_reference_data.txt")
    with domain_range_scale("reference"):
        actual = delta_E_CIE2000(reference[:, :3], reference[:, 3:6], textiles=False)
    np.testing.assert_allclose(actual, reference[:, 6], rtol=0, atol=5e-5)
    write_csv(out/"ciede2000_reference_validation.csv", [{"case": i+1, "expected": float(x), "computed": float(y)} for i,(x,y) in enumerate(zip(reference[:,6],actual))])
    environment = {"python": platform.python_version(), "platform": platform.platform(), "executable": sys.executable,
        "torch": torch.__version__, "numpy": np.__version__, "colour_science": colour.__version__, "device": "cpu",
        "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "threads": threads,
        "interop_threads": torch.get_num_interop_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "adamw_signature": str(inspect.signature(torch.optim.AdamW))}
    write_json(out/"environment.json", environment)
    protocol = {"run_id": out.name, "training_seeds": seeds, "split_seed": 42, "split_sizes": [628,134,134],
        "data_sha256": DATA_SHA, "source_training_args": formal["training_args"], "resolved_data_config": cfg,
        "baseline_train_options": old_protocol["train_options"], "models": list(MODELS), "deterministic_reference": "cielab_arithmetic_mean",
        "seed_policy": "reset Python, NumPy, torch CPU/CUDA separately before EACH model initialization; no sequential inheritance",
        "selection": "validation mean Delta E76, strict improvement exceeding original min_delta; never test or Delta E00",
        "statistics": "9 metrics per seed; mean; sample SD ddof=1; two-sided Student t 95% CI of seed mean, df=n-1",
        "ci_scope": "training seeds conditional on one fixed data split and runtime; not test-sample or split uncertainty",
        "source_files_sha256": {p.relative_to(out).as_posix(): sha(p) for p in source.rglob("*.py")},
        "input_files_sha256": {p.relative_to(out).as_posix(): sha(p) for p in inputs.iterdir() if p.is_file()},
        "ciede2000_reference_cases": 34, "ciede2000_reference_max_absolute_error": float(np.max(abs(actual-reference[:,6])))}
    write_json(out/"protocol.json", protocol)
    return module, trainer, formal, cfg, (train,val,test), encoder, scaler, old_protocol["train_options"], environment


def infer(model, name, records, encoder, scaler, module, options, optical_scaler=None):
    from color_mix.data import make_loader
    if name == "cspnet":
        loader = make_loader(records, encoder, scaler, batch_size=options["batch_size"], shuffle=False)
    else:
        builder = module["OpticalInputBuilder"](encoder, optical_scaler) if name == MODELS[1] else module["FullConcatInputBuilder"](encoder)
        loader = torch.utils.data.DataLoader(module["PairDataset"](records, scaler, builder), batch_size=options["batch_size"], shuffle=False)
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            norm = model(batch if name == "cspnet" else batch[0]).cpu().numpy()
            predictions.append(scaler.inverse_transform(norm))
    return np.concatenate(predictions)


def export_predictions(out, folder, name, seed, split, records, pred, checkpoint_hash):
    true = np.stack([r.target_lab for r in records])
    metrics, de76, de00 = numerical_metrics(pred, true)
    rows = [{"run_id": out.name, "model": name, "training_seed": seed, "split_seed": 42, "split": split,
        "position": i, "sample_id": r.label, "color_a": r.color_a, "color_b": r.color_b,
        "data_sha256": DATA_SHA, "checkpoint_sha256": checkpoint_hash,
        **{f"true_{axis}": float(true[i,j]) for j,axis in enumerate(("L","a","b"))},
        **{f"pred_{axis}": float(pred[i,j]) for j,axis in enumerate(("L","a","b"))},
        "mae_Lab": float(np.abs(pred[i].astype(float)-true[i]).mean()), "de76": de76[i], "de00": de00[i],
        "de76_lt5": int(de76[i]<5), "de00_lt5": int(de00[i]<5)} for i,r in enumerate(records)]
    write_csv(folder/f"predictions_{split}.csv", rows)
    exported = pd.read_csv(folder/f"predictions_{split}.csv", encoding="utf-8-sig", float_precision="round_trip")
    recalculated, _, _ = numerical_metrics(exported[["pred_L","pred_a","pred_b"]], exported[["true_L","true_a","true_b"]])
    np.testing.assert_allclose([recalculated[k] for k in METRICS], [metrics[k] for k in METRICS], rtol=0, atol=1e-12)
    return metrics


def check_selection(result, name, options):
    best, epoch, stale = float("inf"), -1, 0
    for row in result["history"]:
        val = row["val"]["delta_e76_mean"] if name == "cspnet" else row["val_delta_e76_mean"]
        if val < best-options["min_delta"]:
            best, epoch, stale = val, row["epoch"], 0
        else:
            stale += 1
        assert stale < options["patience"] or row is result["history"][-1]
    assert result["best_epoch"] == epoch
    assert len(result["history"]) <= options["epochs"]
    assert len(result["history"]) == options["epochs"] or stale == options["patience"]
    return best


def train_one(out, name, seed, module, trainer, formal, cfg, splits, encoder, scaler, options, environment, event):
    from color_mix.features import StandardScaler
    from color_mix.model import ResidualSymmetricMixNet
    folder = out/"runs"/name/f"seed_{seed}"
    folder.mkdir(parents=True)
    train, val, test = splits
    module["set_seed"](seed)
    torch.save(rng_state(), folder/"rng_before_model_initialization.pt")
    initial_rng_sha = sha(folder/"rng_before_model_initialization.pt")
    config = {"run_id": out.name, "model": name, "training_seed": seed, "split_seed": 42,
              "data_sha256": DATA_SHA, "train_options": options, "environment": environment,
              "seed_policy": "reset separately for this model before initialization", "old_formal_model": False}
    write_json(folder/"config.json", config)
    runtime = {}
    calls = 0
    original_evaluate = trainer.evaluate if name == "cspnet" else module["train_baseline_model"].__globals__["evaluate_model"]

    def observed_evaluate(*args, **kwargs):
        nonlocal calls
        metrics = original_evaluate(*args, **kwargs)
        calls += 1
        frame = inspect.currentframe().f_back
        local = frame.f_locals
        if not runtime and "optimizer" in local:
            runtime.update(optimizer_defaults=dict(local["optimizer"].defaults),
                           parameter_groups=[{k:v for k,v in g.items() if k != "params"} for g in local["optimizer"].param_groups],
                           scheduler_state=local["scheduler"].state_dict())
        if calls == 1 or calls % 25 == 0:
            event("validation_progress", model=name, training_seed=seed, epoch=int(local.get("epoch", calls)),
                  validation_mean_de76=metrics["delta_e76_mean"])
        del frame
        return metrics

    event("training_started", model=name, training_seed=seed)
    start = time.monotonic()
    optical_scaler = None
    if name == "cspnet":
        args_dict = formal["training_args"].copy()
        args_dict.update({k: cfg[k] for k in ("lab_csv","train_csv","rules_csv","extra_rules_csv")})
        args_dict.update(seed=seed, split_seed=42, device="cpu", output_dir=str(folder))
        write_json(folder/"resolved_training_args.json", args_dict)
        trainer.evaluate = observed_evaluate
        try:
            with (folder/"training_stderr.log").open("w", encoding="utf-8") as log, contextlib.redirect_stderr(log):
                result = trainer.train(argparse.Namespace(**args_dict))
                rng_after_original_training = rng_state()
        finally:
            trainer.evaluate = original_evaluate
        cp = torch.load(folder/"best.pt", map_location="cpu", weights_only=False)
        kwargs = {k: cp["model_config"][k] for k in ("numeric_dim","pigment_hidden_dim","pigment_output_dim","pair_hidden_dim","dropout","output_dim","head_type","residual_blocks")}
        model = ResidualSymmetricMixNet(**kwargs)
        model.load_state_dict(cp["model_state"], strict=True)
    else:
        placeholder = StandardScaler(mean=np.zeros(92, np.float32), std=np.ones(92, np.float32))
        optical_builder = module["OpticalInputBuilder"](encoder, placeholder)
        optical_scaler = module["fit_optical_scaler"](train, optical_builder)
        optical_builder.scaler = optical_scaler
        builder = optical_builder if name == MODELS[1] else module["FullConcatInputBuilder"](encoder)
        cls = module["OpticalOnlySymmetricMLP"] if name == MODELS[1] else module["NonSymmetricConcatMLP"]
        kwargs = {"feature_dim": builder.feature_dim, "hidden_dim": options["hidden_dim"], "dropout": options["dropout"]}
        if name == MODELS[1]:
            kwargs["embedding_dim"] = options["embedding_dim"]
        model = cls(**kwargs)
        original_train = module["train_baseline_model"]
        original_train.__globals__["evaluate_model"] = observed_evaluate
        try:
            result = original_train(name, model, train, val, test, scaler, builder, options, torch.device("cpu"))
            rng_after_original_training = rng_state()
        finally:
            original_train.__globals__["evaluate_model"] = original_evaluate
        cp = {"model_state": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
              "model_class": cls.__name__, "model_kwargs": kwargs, "encoder": encoder.to_dict(),
              "target_scaler": scaler.to_dict(), "optical_scaler": optical_scaler.to_dict() if name == MODELS[1] else None}
    torch.save(rng_after_original_training, folder/"rng_after_training_and_original_final_evaluations.pt")
    best = check_selection(result, name, options)
    cp.update(run_id=out.name, model_name=name, training_seed=seed, split_seed=42, data_sha256=DATA_SHA,
              split_sizes={"train":628,"val":134,"test":134}, model_kwargs=kwargs,
              best_epoch=result["best_epoch"], trained_epochs=len(result["history"]), best_val_delta_e76=best,
              selection_metric="validation mean Delta E76; original min_delta=0.0001", train_options=options,
              environment=environment, optimizer_runtime=runtime)
    torch.save(cp, folder/"best.pt")
    write_json(folder/"original_function_result.json", result)
    history = [{"epoch":r["epoch"], "train_loss":r["train_mse_normalized"],
                "val_mean_de76":r["val"]["delta_e76_mean"], "lr":r["lr"]} for r in result["history"]] if name == "cspnet" else result["history"]
    write_csv(folder/"training_history.csv", history)
    write_json(folder/"optimizer_runtime.json", runtime)
    # Reload saved weights independently; every subsequent test pass is final evaluation only.
    saved = torch.load(folder/"best.pt", map_location="cpu", weights_only=False)
    restored = ResidualSymmetricMixNet(**kwargs) if name == "cspnet" else module[saved["model_class"]](**kwargs)
    restored.load_state_dict(saved["model_state"], strict=True)
    checkpoint_hash = sha(folder/"best.pt")
    summaries = {}
    for split, records in (("val",val),("test",test)):
        pred = infer(restored, name, records, encoder, scaler, module, options, optical_scaler)
        expected = infer(model, name, records, encoder, scaler, module, options, optical_scaler)
        np.testing.assert_array_equal(pred, expected)
        summaries[split] = export_predictions(out, folder, name, seed, split, records, pred, checkpoint_hash)
    elapsed = time.monotonic()-start
    row = {"run_id": out.name, "model":name, "model_display":NAMES[name], "training_seed":seed, "split_seed":42,
           "test_count":134, "data_sha256":DATA_SHA, "best_epoch":result["best_epoch"], "trained_epochs":len(result["history"]),
           "best_val_de76_original_precision":best, "parameters":sum(p.numel() for p in restored.parameters()),
           "seconds":elapsed, "checkpoint":(folder/"best.pt").relative_to(out).as_posix(), "checkpoint_sha256":checkpoint_hash,
           "initial_rng_file_sha256":initial_rng_sha, "checkpoint_reload_exact":True, "selection_replay_verified":True,
           **summaries["test"]}
    write_json(folder/"completed.json", {"row":row, "validation_metrics_float64_raw_lab":summaries["val"]})
    event("training_finished", model=name, training_seed=seed, best_epoch=row["best_epoch"], trained_epochs=row["trained_epochs"], seconds=round(elapsed,2))
    return row


def compare_seed42(out, rows):
    formal = read_json(out/"inputs/formal_baseline_results.json")
    old = {r["baseline"]:r for r in formal["results"]}
    comparisons = []
    for name in MODELS:
        new = next(r for r in rows if r["model"] == name and r["training_seed"] == 42)
        original_result = read_json(out/"runs"/name/"seed_42/original_function_result.json")["test"]
        legacy = read_json(out/"inputs/formal_cspnet_metrics.json")["test"] if name == "cspnet" else old[name]["test"]
        for key in ("mae_Lab", "delta_e76_mean", "delta_e76_median", "delta_e76_p95"):
            comparisons.append({"model":name,"reference":"old_formal_original_float32_aggregation", "metric":key,
                                "old_value":legacy[key],"new_seed42_value":original_result[key],
                                "new_minus_old":original_result[key]-legacy[key]})
        p = out/"inputs"/("formal_cspnet_test_predictions.csv" if name == "cspnet" else f"previous_{name}_test.csv")
        df = pd.read_csv(p, encoding="utf-8-sig", float_precision="round_trip")
        previous,_,_ = numerical_metrics(df[["pred_L","pred_a","pred_b"]],df[["true_L","true_a","true_b"]])
        for key in METRICS:
            comparisons.append({"model":name,"reference":"old_formal_saved_predictions" if name == "cspnet" else "previous_seed42_sequential_rng_reproduction",
                                "metric":key,"old_value":previous[key],"new_seed42_value":new[key],"new_minus_old":new[key]-previous[key]})
    write_csv(out/"seed42_vs_previous_results.csv", comparisons)
    return comparisons


def finalize(out, rows, reference):
    df = pd.DataFrame(rows)
    assert len(df) == 15 and not df.duplicated(["model","training_seed"]).any()
    summary = []
    for model in MODELS:
        sub = df[df.model.eq(model)]
        assert set(sub.training_seed) == {0,1,2,3,42}
        write_csv(out/f"{model}_per_seed_test_metrics.csv", sub.to_dict("records"))
        for key in METRICS:
            values = sub[key].to_numpy(float)
            n, sd = len(values), float(values.std(ddof=1))
            mean = float(values.mean()); half = float(t.ppf(.975,n-1)*sd/np.sqrt(n))
            summary.append({"model":model,"model_display":NAMES[model],"metric":key,"n_seeds":n,"mean":mean,"sample_sd":sd,
                            "ci95_low":mean-half,"ci95_high":mean+half,"ci_method":"Student t interval of seed mean, df=4",
                            "uncertainty_unit":"independent training seeds; fixed split and environment"})
    write_csv(out/"per_seed_test_metrics.csv", rows)
    write_csv(out/"multi_seed_run_summary.csv", [{k:v for k,v in r.items() if k not in METRICS} for r in rows])
    write_csv(out/"mean_sd_summary.csv", summary)
    write_csv(out/"ci95_summary.csv", summary)
    wide = [{"model":NAMES[m],"n_seeds":5,**{k:f"{next(r for r in summary if r['model']==m and r['metric']==k)['mean']:.4f} +/- {next(r for r in summary if r['model']==m and r['metric']==k)['sample_sd']:.4f}" for k in METRICS}} for m in MODELS]
    write_csv(out/"mean_plus_minus_sd_table.csv", wide)
    paired = []
    for other in MODELS[1:]:
        a=df[df.model.eq("cspnet")].set_index("training_seed").sort_index()
        b=df[df.model.eq(other)].set_index("training_seed").sort_index()
        for key in METRICS:
            differences = (a[key]-b[key]).to_numpy(float)
            mean,sd=float(differences.mean()),float(differences.std(ddof=1))
            half=float(t.ppf(.975,4)*sd/np.sqrt(5))
            paired.append({"comparison":f"cspnet_minus_{other}","metric":key,"n_paired_seeds":5,"mean_difference":mean,
                           "sample_sd_of_paired_differences":sd,"ci95_low":mean-half,"ci95_high":mean+half,
                           "note":"seed-level paired descriptive contrast; no multiplicity adjustment or significance claim"})
    write_csv(out/"paired_seed_differences.csv", paired)
    comparisons=compare_seed42(out, rows)
    lines=["# Fixed-split multi-seed results", "", "All values below are newly computed. Old formal results remain separate.", "",
           "Five independent training seeds: 0, 1, 2, 3, 42. Split seed=42; 628/134/134; archived dataset SHA-256: "+DATA_SHA+".",
           "All 15 runs use the same CPU runtime. Each model is reseeded separately. No seed was selected or omitted based on test results.", "",
           "## Test metrics across training seeds", "", "| Model | Metric | n | Mean | Sample SD | 95% CI of seed mean |", "|---|---|---:|---:|---:|---|" ]
    for r in summary:
        lines.append(f"| {r['model_display']} | {r['metric']} | 5 | {r['mean']:.4f} | {r['sample_sd']:.4f} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] |")
    lines += ["", "## Deterministic reference", "", "CIELAB-mean is evaluated once, not five independent runs:", "", "| Metric | Value |", "|---|---:|"]
    lines += [f"| {k} | {reference[k]:.4f} |" for k in METRICS]
    lines += ["", "## Seed 42 versus previous runs", "", "| Model | Reference | Metric | Old | New seed 42 | New minus old |", "|---|---|---|---:|---:|---:|"]
    for r in comparisons:
        if r["metric"] in ("delta_e76_mean","de76_mean","de00_mean"):
            lines.append(f"| {NAMES[r['model']]} | {r['reference']} | {r['metric']} | {r['old_value']:.6f} | {r['new_seed42_value']:.6f} | {r['new_minus_old']:+.6f} |")
    lines += ["", "The original CSP-Net checkpoint recorded CUDA; the new batch uses CPU. Its seed-42 difference is an observed reproduction difference, not evidence attributable only to reseeding. Optical-only originally started from seed42; concatenation originally inherited RNG after optical training. New concatenation instead starts from seed42 itself. All original results are preserved; no old Delta E76 is paired with new Delta E00.",
              "", "## Scope and interpretation", "", "SD is computed over five per-seed metric values (ddof=1), not 670 pooled errors. The two-sided 95% interval is mean +/- t(0.975,4)*SD/sqrt(5), an approximate CI for the mean across training seeds. It does not quantify test-sample, data-split or cross-environment uncertainty. Small n and the t approximation limit precision. Paired differences use identical seed labels and fixed test IDs, without claims of statistical significance or multiplicity correction.",
              "", "These experiments quantify observed variability under training randomness conditional on ONE fixed split; they do not assess data-partition variability or establish a universal stability guarantee.",
              "", "All original network and training definitions were copied byte-for-byte. Original checkpoint selection and early stopping are replay-verified. CIEDE2000 was never used for model selection. MAE_Lab is mean absolute coordinate error over N x 3. Prediction metrics use raw archived float32 ground truth and denormalized float32 predictions converted to float64; original-function float32 metrics are retained separately for reproduction comparisons. Numerical target normalize/inverse-normalize rounding in the CSP trainer is not changed.",
              "", "See SOURCE_AND_HISTORY_AUDIT.md, protocol.json, verification.json and per-run config/RNG/checkpoint/prediction files for provenance."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    def get(model,key):
        return next(r for r in summary if r["model"]==model and r["metric"]==key)
    english="To assess variability due to training randomness, each trainable model was independently trained using five seeds (0, 1, 2, 3 and 42), while retaining the archived dataset and the same training/validation/test partition (628/134/134; split seed 42). All new runs used the same CPU environment and the original architecture, optimization, scheduling and early-stopping settings. The random-number generators were reset separately before initializing each model. Checkpoints were selected exclusively by validation-set mean CIE 1976 color difference. "
    for model in MODELS:
        a,b=get(model,"de76_mean"),get(model,"de00_mean")
        english+=f"{NAMES[model]} achieved test mean Delta E*ab of {a['mean']:.3f} +/- {a['sample_sd']:.3f} and mean Delta E00 of {b['mean']:.3f} +/- {b['sample_sd']:.3f} (mean +/- sample SD across seeds). "
    a=get("cspnet","de76_mean"); b=get("cspnet","de00_mean")
    english+=f"The corresponding approximate 95% Student t confidence intervals for the CSP-Net seed means were [{a['ci95_low']:.3f}, {a['ci95_high']:.3f}] and [{b['ci95_low']:.3f}, {b['ci95_high']:.3f}], respectively (n=5, df=4). The parameter-free CIELAB-mean predictor was evaluated once. These statistics quantify training-seed variability conditional on a fixed data partition; they do not quantify uncertainty from resampling test cases or changing the partition."
    (out/"SECTION_4_2_ADDITION_EN.md").write_text(english+"\n",encoding="utf-8")
    response="We thank the reviewer for requesting an assessment of variability. Our source and history audit identified earlier CSP-Net seed sweeps that changed the data partition, and a fixed-partition sweep with a different hidden width. Neither provided a directly matched fixed-partition comparison with the two learned baselines. We therefore added 15 fresh trainings: five independently initialized runs for each of CSP-Net, the optical-only symmetric MLP and the asymmetric-concatenation MLP. All use the same archived data, fixed split seed 42 and 628/134/134 partition. The original architectures and training/validation selection protocols were retained. The original baseline entry point seeded once before training the two models sequentially; the new evaluation resets the RNGs independently for each model and seed. Seed-42 differences from the original results are reported separately, and no formal artifact has been replaced. "
    response+=english+" Per-run weights, configurations, RNG states, sample IDs, true/predicted Lab values and data hashes are supplied. All nine requested metrics and seed-level mean, sample SD and approximate 95% intervals are provided in the supplementary tables. We do not interpret these results as an evaluation of data-split variability or claim statistical significance from unadjusted exploratory comparisons."
    (out/"REVIEWER_02_RESPONSE_EN.md").write_text(response+"\n",encoding="utf-8")
    protected=read_json(out/"protected_original_files_sha256.json")
    changed=[p for p,h in protected.items() if not (WORKSPACE/p).is_file() or sha(WORKSPACE/p)!=h]
    assert not changed, changed
    protocol=read_json(out/"protocol.json")
    assert all(sha(out/p)==h for p,h in {**protocol["input_files_sha256"],**protocol["source_files_sha256"]}.items())
    write_json(out/"verification.json", {"status":"passed","completed_independent_trainings":15,"seeds_per_model":5,
        "fixed_split_seed":42,"split_sizes":[628,134,134],"same_test_ids_and_ground_truth":True,
        "all_original_files_unchanged":True,"protected_original_file_count":len(protected),"changed_original_files":changed,
        "network_and_trainer_snapshots_unchanged":True,"all_checkpoint_selection_replays_passed":True,
        "all_checkpoint_reload_predictions_exact":True,"exported_metric_roundtrip_verified":True,
        "test_or_delta_e00_used_for_selection":False,"per_seed_aggregation_not_pooled":True,
        "ci_method":"Student t, seed metric unit, n=5, df=4","source_and_input_hashes_verified":True})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    seeds=[0,1,2,3,42]
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    out=HERE/f"fixedsplit42_5seeds_{stamp}_{uuid.uuid4().hex[:6]}"
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def event(kind,**kw):
        obj={"event":kind,"elapsed_seconds":round(time.monotonic()-started,2),**kw}
        with (out/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(obj)+"\n")
        print(json.dumps(obj),flush=True)
    print("OUTPUT_DIRECTORY="+str(out),flush=True)
    write_json(out/"status.json",{"status":"preparing","run_id":out.name})
    try:
        module,trainer,formal,cfg,splits,encoder,scaler,options,env=prepare(out,seeds,args.threads)
        write_json(out/"status.json",{"status":"training","planned_runs":15})
        refdir=out/"deterministic_reference";refdir.mkdir()
        pred=np.stack([(encoder.lab_by_code[r.color_a]+encoder.lab_by_code[r.color_b])*.5 for r in splits[2]])
        reference=export_predictions(out,refdir,"cielab_arithmetic_mean","not_applicable","test",splits[2],pred,"parameter_free")
        write_json(refdir/"metrics.json",reference)
        write_csv(out/"deterministic_reference_metrics.csv",[{"model":"cielab_arithmetic_mean","n_training_runs":0,**reference}])
        rows=[]
        for seed in seeds:
            for name in MODELS:
                row=train_one(out,name,seed,module,trainer,formal,cfg,splits,encoder,scaler,options,env,event)
                rows.append(row)
                write_csv(out/"per_seed_test_metrics.csv",rows)
                write_json(out/"status.json",{"status":"training","completed_runs":len(rows),"planned_runs":15})
        finalize(out,rows,reference)
        write_json(out/"status.json",{"status":"complete","completed_runs":15,"elapsed_seconds":time.monotonic()-started})
        event("all_completed",completed_runs=15)
    except Exception as error:
        write_json(out/"status.json",{"status":"failed","error_type":type(error).__name__,"error":str(error)})
        raise


if __name__=="__main__":
    main()
