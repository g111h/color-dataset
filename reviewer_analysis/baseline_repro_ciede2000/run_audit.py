"""Reproduce the archived baseline protocol without editing its implementation.

Uses the archived train_baseline_model verbatim. Additional evaluation and model
reconstruction occur only after BOTH original training calls, preserving the
single-seed sequential RNG order of the original main().
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import os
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
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
ARCHIVE = WORKSPACE / "color-dataset_reproduce_520_currentcode_olddata"
FORMAL = PROJECT / "outputs/baselines_aaa_final/baseline_comparison.json"
EXPECTED_DATA_SHA256 = "004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb"
NAMES = ("cielab_arithmetic_mean", "optical_only_symmetric_mlp", "non_symmetric_concat_mlp")
METRICS = ("mean", "median", "p95", "lt5_percent")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    # ReduceLROnPlateau retains a symbolic mode_worse=+inf even after training.
    # Represent that diagnostic sentinel explicitly; prediction metrics are finite.
    def safe(item):
        if isinstance(item, dict):
            return {k: safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        if isinstance(item, float) and np.isinf(item):
            return "Infinity" if item > 0 else "-Infinity"
        return item
    path.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    count = int(np.count_nonzero(values < 5))
    return {"count": len(values), "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95, method="linear")),
            "lt5_count": count, "lt5_percent": count / len(values) * 100}


def rng_state() -> dict:
    ns = np.random.get_state()
    return {"python": random.getstate(), "numpy": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def protected_files() -> list[Path]:
    paths = set()
    for root in (PROJECT, ARCHIVE):
        for sub in ("src", "scripts", "data"):
            paths.update(p for p in (root / sub).rglob("*") if p.is_file() and p.suffix in (".py", ".csv"))
        for sub in ("outputs/aaa_final", "outputs/baselines_aaa_final"):
            paths.update(p for p in (root / sub).rglob("*") if p.is_file())
        for name in ("requirements.txt", "pyproject.toml", "README.md"):
            if (root / name).is_file():
                paths.add(root / name)
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The installed PyTorch cannot use CUDA; no dependencies will be changed.")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    run_id = f"baseline_seed42_{stamp}_{uuid.uuid4().hex[:6]}"
    out = HERE / run_id
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def event(kind: str, **fields) -> None:
        row = {"event": kind, "elapsed_seconds": round(time.monotonic() - started, 2), **fields}
        line = json.dumps(row, ensure_ascii=True)
        print(line, flush=True)
        with (out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    write_json(out / "status.json", {"run_id": run_id, "status": "preparing"})
    manifest = {str(p.relative_to(WORKSPACE)).replace("\\", "/"): digest(p) for p in protected_files()}
    write_json(out / "protected_original_files_sha256.json", manifest)
    formal = json.loads(FORMAL.read_text(encoding="utf-8"))
    original_results = {r["baseline"]: r for r in formal["results"]}
    lab_rel = formal["config"]["lab_csv"]
    original_data = ARCHIVE / lab_rel
    if digest(original_data) != EXPECTED_DATA_SHA256:
        raise RuntimeError("Archived training table no longer matches the audited formal data version.")

    inputs = out / "inputs"
    inputs.mkdir()
    source = out / "source_snapshot/archive_project"
    (source / "scripts").mkdir(parents=True)
    shutil.copy2(ARCHIVE / "scripts/evaluate_baselines.py", source / "scripts/evaluate_baselines.py")
    for p in (ARCHIVE / "src/color_mix").glob("*.py"):
        target = source / "src/color_mix" / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    shutil.copy2(original_data, inputs / "archived_training_table.csv")
    shutil.copy2(FORMAL, inputs / "formal_baseline_results.json")
    shutil.copy2(PROJECT / "outputs/aaa_final/best.pt", inputs / "formal_cspnet_reference.pt")
    shutil.copy2(PROJECT / "outputs/aaa_final/error_analysis/per_sample_test.csv", inputs / "formal_cspnet_test_predictions.csv")
    shutil.copy2(PROJECT / "outputs/aaa_final/validation_analysis/per_sample_val.csv", inputs / "formal_cspnet_val_predictions.csv")
    reference_source = PROJECT / "reviewer_analysis/color_difference_comparison/ciede2000_reference_data.txt"
    shutil.copy2(reference_source, inputs / "ciede2000_reference_data.txt")
    cfg = copy.deepcopy(formal["config"])
    cfg["lab_csv"] = str(inputs / "archived_training_table.csv")
    cfg["train_csv"] = cfg["lab_csv"]
    cfg["extra_lab_csv"] = []
    rule_sources = [formal["config"]["rules_csv"], *formal["config"]["extra_rules_csv"]]
    copied_rules = []
    for i, rel in enumerate(rule_sources):
        dst = inputs / f"rules_{i}.csv"
        shutil.copy2(ARCHIVE / rel, dst)
        copied_rules.append(str(dst))
    cfg["rules_csv"], cfg["extra_rules_csv"] = copied_rules[0], copied_rules[1:]
    options = copy.deepcopy(formal["train_options"])
    if cfg["seed"] != 42 or cfg["split_seed"] is not None:
        raise RuntimeError("Unexpected formal random-seed protocol.")

    inventory = []
    for root in WORKSPACE.iterdir():
        if not root.is_dir() or not root.name.startswith("color-dataset"):
            continue
        for p in (root / "outputs").rglob("*.pt"):
            c = torch.load(p, map_location="cpu", weights_only=True)
            state = c.get("model_state", {})
            inventory.append({"path": str(p.relative_to(WORKSPACE)).replace("\\", "/"),
                              "sha256": digest(p), "model": c.get("model_config", {}).get("model"),
                              "best_epoch": c.get("best_epoch"),
                              "optical_baseline_signature": any(k.startswith("encoder.0.") for k in state),
                              "concat_baseline_signature": "net.0.weight" in state and list(state["net.0.weight"].shape) == [128, 214]})
    write_json(out / "existing_weight_inventory.json", inventory)
    if any(r["optical_baseline_signature"] or r["concat_baseline_signature"] for r in inventory):
        raise RuntimeError("A possible baseline weight was found: verify its provenance before retraining.")
    module = runpy.run_path(str(source / "scripts/evaluate_baselines.py"))
    from color_mix.data import build_feature_encoder
    from color_mix.features import PigmentFeatureEncoder, StandardScaler
    from torch.utils.data import DataLoader

    environment = {"python": platform.python_version(), "python_executable": sys.executable,
                   "platform": platform.platform(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "colour_science": colour.__version__,
                   "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                   "device": args.device, "torch_threads": torch.get_num_threads(),
                   "torch_interop_threads": torch.get_num_interop_threads(),
                   "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                   "cudnn_deterministic": torch.backends.cudnn.deterministic,
                   "cudnn_benchmark": torch.backends.cudnn.benchmark,
                   "adamw_signature": str(inspect.signature(torch.optim.AdamW)),
                   "scheduler_signature": str(inspect.signature(torch.optim.lr_scheduler.ReduceLROnPlateau)),
                   "historical_environment": "not recorded; bitwise identity is not assumed"}
    write_json(out / "environment.json", environment)
    write_json(out / "protocol.json", {"run_id": run_id, "formal_config": formal["config"],
               "resolved_config": cfg, "train_options": options, "data_sha256": EXPECTED_DATA_SHA256,
               "source_sha256": digest(source / "scripts/evaluate_baselines.py"),
               "seed_policy": "set_seed(42) once, optical training then concat training, as original main",
               "selection_metric": "validation mean Delta E76 only; absolute min_delta=0.0001",
               "extra_evaluation_policy": "No added predictions or model initialization between the two original training calls",
               "reported_metrics_dtype": "float64 recalculation from the same saved float32 Lab predictions",
               "legacy_reproduction_dtype": "original aggregate_metrics float32",
               "delta_e00_parameters": {"kL": 1, "kC": 1, "kH": 1, "textiles": False},
               "threshold": "strict < 5 on unrounded values; percentages are 100 times the ratio",
               "percentile": "numpy percentile, linear interpolation", "environment": environment})

    module["set_seed"](42)
    train, val, test, tables = module["load_record_splits"](cfg)
    if [len(train), len(val), len(test)] != [628, 134, 134]:
        raise RuntimeError("Formal split sizes were not reproduced.")
    split_records = {"train": train, "val": val, "test": test}
    pairs = [set(r.pair_key for r in records) for records in split_records.values()]
    if any(pairs[i] & pairs[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("Unordered pair overlaps across splits.")
    write_csv(out / "split_manifest.csv", [
        {"split": split, "position": i, "sample_id": r.label, "color_a": r.color_a,
         "color_b": r.color_b, "pair_key": "+".join(r.pair_key), "data_sha256": EXPECTED_DATA_SHA256}
        for split, records in split_records.items() for i, r in enumerate(records)])
    encoder = build_feature_encoder(tables, module["existing_rule_paths"](cfg), train_records=train,
                                    use_spectrum=True, use_lab_features=True, spectrum_min=cfg["spectrum_min"],
                                    spectrum_max=cfg["spectrum_max"], spectrum_step=cfg["spectrum_step"],
                                    drop_input_features=cfg["drop_input_feature"], spectrum_feature_mode=cfg["spectrum_feature_mode"])
    target_scaler = StandardScaler.fit(np.stack([r.target_lab for r in train]))
    reference_ckpt = torch.load(inputs / "formal_cspnet_reference.pt", map_location="cpu", weights_only=True)
    for key in ("mean", "std"):
        np.testing.assert_array_equal(getattr(target_scaler, key), reference_ckpt["target_scaler"][key])
        np.testing.assert_array_equal(getattr(encoder.numeric_scaler, key), reference_ckpt["encoder"]["numeric_scaler"][key])
    for split, records in (("val", val), ("test", test)):
        with (inputs / f"formal_cspnet_{split}_predictions.csv").open(encoding="utf-8-sig") as stream:
            saved = {r["label"]: r for r in csv.DictReader(stream)}
        if set(saved) != {r.label for r in records}:
            raise RuntimeError("Split IDs differ from the formal CSP-Net experiment.")
        for r in records:
            np.testing.assert_allclose(r.target_lab, [float(saved[r.label][f"true_{a}"]) for a in ("L", "a", "b")], rtol=0, atol=1e-12)
    placeholder = StandardScaler(mean=np.zeros(92, dtype=np.float32), std=np.ones(92, dtype=np.float32))
    optical = module["OpticalInputBuilder"](encoder, placeholder)
    optical.scaler = module["fit_optical_scaler"](train, optical)
    concat = module["FullConcatInputBuilder"](encoder)
    assert optical.feature_dim == 92 and concat.feature_dim == 107
    arithmetic_legacy = {split: module["evaluate_cielab_mean"](records, encoder) for split, records in (("val", val), ("test", test))}
    for split in arithmetic_legacy:
        for key, value in arithmetic_legacy[split].items():
            if value != original_results[NAMES[0]][split][key]:
                raise RuntimeError(f"Arithmetic baseline did not exactly reproduce the formal {split}/{key}.")
    event("data_and_arithmetic_reproduction_verified", run_id=run_id, output=str(out), data_sha256=EXPECTED_DATA_SHA256,
          split_sizes=[628, 134, 134], arithmetic_test=arithmetic_legacy["test"], existing_weights_scanned=len(inventory))
    write_json(out / "status.json", {"run_id": run_id, "status": "training", "device": args.device})

    # Observation only: call the unmodified evaluate function and return it unchanged.
    # No extra DataLoader iteration, model initialization, or RNG operation here.
    original_train = module["train_baseline_model"]
    original_evaluate = original_train.__globals__["evaluate_model"]
    active = {"name": "", "last_logged_epoch": 0}
    optimizer_settings = {}

    def observed_evaluate(*a, **kw):
        metrics = original_evaluate(*a, **kw)
        frame = inspect.currentframe().f_back
        epoch = frame.f_locals.get("epoch", 0)
        if "optimizer" in frame.f_locals:
            optimizer_settings[active["name"]] = {
                "adamw_defaults": frame.f_locals["optimizer"].defaults.copy(),
                "scheduler_state_at_last_evaluation": frame.f_locals["scheduler"].state_dict()}
        if epoch and epoch != active["last_logged_epoch"] and (epoch == 1 or epoch % 10 == 0):
            event("validation", baseline=active["name"], epoch=epoch, mean_de76=metrics["delta_e76_mean"])
            active["last_logged_epoch"] = epoch
        del frame
        return metrics

    original_train.__globals__["evaluate_model"] = observed_evaluate
    trained_results = {}
    models = {}
    for name, cls, builder in ((NAMES[1], module["OpticalOnlySymmetricMLP"], optical),
                               (NAMES[2], module["NonSymmetricConcatMLP"], concat)):
        active.update(name=name, last_logged_epoch=0)
        before_initialization = rng_state()
        kwargs = {"feature_dim": builder.feature_dim, "hidden_dim": options["hidden_dim"], "dropout": options["dropout"]}
        if name == NAMES[1]:
            kwargs["embedding_dim"] = options["embedding_dim"]
        model = cls(**kwargs)
        event("training_started", baseline=name, parameters=sum(p.numel() for p in model.parameters()))
        result = original_train(name, model, train, val, test, target_scaler, builder, options, torch.device(args.device))
        # The original routine has ALREADY restored its validation-Delta-E76 best state.
        # Saving this state and metadata does not consume random numbers.
        directory = out / name
        directory.mkdir()
        ckpt = {"run_id": run_id, "baseline": name, "model_class": cls.__name__, "model_kwargs": kwargs,
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "encoder": encoder.to_dict(), "target_scaler": target_scaler.to_dict(),
                "optical_scaler": optical.scaler.to_dict() if name == NAMES[1] else None,
                "train_options": options, "data_sha256": EXPECTED_DATA_SHA256,
                "source_sha256": digest(source / "scripts/evaluate_baselines.py"),
                "best_epoch": result["best_epoch"], "trained_epochs": result["trained_epochs"],
                "selection_metric": "validation mean Delta E76; original min_delta logic",
                "best_val_delta_e76": result["val"]["delta_e76_mean"],
                "rng_before_initialization": before_initialization,
                "environment": environment, "optimizer_settings": optimizer_settings[name]}
        torch.save(ckpt, directory / "best.pt")
        torch.save(rng_state(), directory / "rng_after_original_training_and_final_evaluations.pt")
        write_json(directory / "original_protocol_training_result.json", result)
        write_csv(directory / "training_history.csv", result["history"])
        trained_results[name] = result
        models[name] = model
        event("training_finished", baseline=name, best_epoch=result["best_epoch"], trained_epochs=result["trained_epochs"],
              new_test_mean_de76=result["test"]["delta_e76_mean"], formal_test_mean_de76=original_results[name]["test"]["delta_e76_mean"])
    original_train.__globals__["evaluate_model"] = original_evaluate

    # Only now perform supplementary evaluation and independent checkpoint reloads.
    reference = np.loadtxt(inputs / "ciede2000_reference_data.txt")
    assert reference.shape == (34, 7)
    with domain_range_scale("reference"):
        ref_actual = delta_E_CIE2000(reference[:, :3], reference[:, 3:6], textiles=False)
    np.testing.assert_allclose(ref_actual, reference[:, 6], rtol=0, atol=5e-5)
    write_csv(out / "ciede2000_reference_validation.csv", [{"case": i + 1, "expected": float(r), "computed": float(v), "absolute_difference": float(abs(r-v))}
              for i, (r, v) in enumerate(zip(reference[:, 6], ref_actual))])
    all_summaries, comparisons, distributions = [], [], []
    json_summaries = {}
    for name in NAMES:
        directory = out / name
        directory.mkdir(exist_ok=True)
        if name == NAMES[0]:
            checkpoint_hash = "not_applicable_parameter_free_rule"
            write_json(directory / "predictor.json", {"rule": "(Lab_A + Lab_B) * 0.5, float32 as original", "encoder": encoder.to_dict(),
                       "run_id": run_id, "data_sha256": EXPECTED_DATA_SHA256})
            inference_encoder = encoder
            scaler = target_scaler
        else:
            cp = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
            cls = module[cp["model_class"]]
            restored = cls(**cp["model_kwargs"])
            restored.load_state_dict(cp["model_state"], strict=True)
            restored.to(args.device).eval()
            inference_encoder = PigmentFeatureEncoder.from_dict(cp["encoder"])
            scaler = StandardScaler.from_dict(cp["target_scaler"])
            inference_builder = (module["OpticalInputBuilder"](inference_encoder, StandardScaler.from_dict(cp["optical_scaler"]))
                                 if name == NAMES[1] else module["FullConcatInputBuilder"](inference_encoder))
            checkpoint_hash = digest(directory / "best.pt")
        json_summaries[name] = {}
        for split, records in (("val", val), ("test", test)):
            if name == NAMES[0]:
                pred = np.stack([(inference_encoder.lab_by_code[r.color_a] + inference_encoder.lab_by_code[r.color_b]) * .5 for r in records]).astype(np.float32)
                true = np.stack([r.target_lab for r in records]).astype(np.float32)
                legacy = arithmetic_legacy[split]
            else:
                loader = DataLoader(module["PairDataset"](records, scaler, inference_builder), batch_size=options["batch_size"], shuffle=False)
                pred_batches, true_batches, original_batches = [], [], []
                models[name].eval()
                with torch.no_grad():
                    for x, _, y in loader:
                        x = x.to(args.device)
                        norm = restored(x).cpu().numpy()
                        original_batches.append(models[name](x).cpu().numpy())
                        pred_batches.append(scaler.inverse_transform(norm))
                        true_batches.append(y.numpy())
                pred, true = np.concatenate(pred_batches), np.concatenate(true_batches)
                expected = scaler.inverse_transform(np.concatenate(original_batches))
                np.testing.assert_array_equal(pred, expected)
                legacy = module["aggregate_metrics"](pred, true)
                for key in legacy:
                    np.testing.assert_allclose(legacy[key], trained_results[name][split][key], atol=1e-7, rtol=0)
            p64, t64 = pred.astype(np.float64), true.astype(np.float64)
            de76 = np.linalg.norm(p64-t64, axis=1)
            with domain_range_scale("reference"):
                de00 = np.asarray(delta_E_CIE2000(t64, p64, textiles=False))
                np.testing.assert_allclose(de00, delta_E_CIE2000(p64, t64, textiles=False), atol=1e-12)
            if not np.isfinite(de00).all() or np.any(de00 < 0):
                raise RuntimeError("Invalid CIEDE2000 values.")
            summaries = {"CIE76": stats(de76), "CIEDE2000": stats(de00)}
            json_summaries[name][split] = {"paired_metrics": summaries, "legacy_float32_delta_e76": legacy,
                                           "best_epoch": 0 if name == NAMES[0] else trained_results[name]["best_epoch"],
                                           "checkpoint_sha256": checkpoint_hash}
            rows = [{"run_id": run_id, "baseline": name, "split": split, "position": i,
                     "sample_id": r.label, "color_a": r.color_a, "color_b": r.color_b, "pair_key": "+".join(r.pair_key),
                     "data_sha256": EXPECTED_DATA_SHA256, "checkpoint_sha256": checkpoint_hash,
                     **{f"true_{axis}": float(true[i,j]) for j, axis in enumerate(("L","a","b"))},
                     **{f"pred_{axis}": float(pred[i,j]) for j, axis in enumerate(("L","a","b"))},
                     "delta_e76": float(de76[i]), "delta_e00": float(de00[i]),
                     "delta_e76_lt5": int(de76[i] < 5), "delta_e00_lt5": int(de00[i] < 5)} for i,r in enumerate(records)]
            write_csv(directory / f"per_sample_{split}.csv", rows)
            for metric, summary in summaries.items():
                all_summaries.append({"run_id": run_id, "baseline": name, "split": split, "metric": metric,
                                      "data_sha256": EXPECTED_DATA_SHA256, **summary})
                values = de76 if metric == "CIE76" else de00
                edges = (0,1,2,3,5,np.inf)
                for lo,hi in zip(edges[:-1], edges[1:]):
                    n = int(np.count_nonzero((values >= lo) & (values < hi)))
                    distributions.append({"baseline": name, "split": split, "metric": metric,
                                          "interval": f"[{lo},{hi})", "count": n, "percent": n / len(values) * 100})
            formal_metrics = original_results[name][split]
            mapping = {"mean": "delta_e76_mean", "median": "delta_e76_median", "p95": "delta_e76_p95", "lt5_percent": "delta_e76_lt5_ratio"}
            for metric, key in mapping.items():
                scale = 100 if metric == "lt5_percent" else 1
                old = formal_metrics[key] * scale
                new_legacy = legacy[key] * scale
                comparisons.append({"baseline": name, "split": split, "statistic": metric,
                                    "formal_old_run_de76": old, "new_run_legacy_de76": new_legacy,
                                    "new_minus_formal": new_legacy-old,
                                    "within_declared_tolerance": abs(new_legacy-old) <= (1e-10 if metric == "lt5_percent" else 1e-5),
                                    "tolerance": 1e-10 if metric == "lt5_percent" else 1e-5,
                                    "new_run_float64_de76": summaries["CIE76"][metric],
                                    "new_run_float64_minus_legacy": summaries["CIE76"][metric]-new_legacy,
                                    "run_id": run_id, "data_sha256": EXPECTED_DATA_SHA256})
    write_csv(out / "paired_metrics_all_splits.csv", all_summaries)
    write_csv(out / "paired_test_metrics.csv", [r for r in all_summaries if r["split"] == "test"])
    write_csv(out / "reproduction_vs_formal_de76.csv", comparisons)
    write_csv(out / "error_distributions.csv", distributions)
    write_json(out / "paired_metrics.json", json_summaries)
    write_json(out / "optimizer_runtime_settings.json", optimizer_settings)

    # Round-trip audit of exported predictions, independent of the in-memory rows.
    for name in NAMES:
        for split in ("val", "test"):
            with (out / name / f"per_sample_{split}.csv").open(encoding="utf-8-sig") as stream:
                exported = list(csv.DictReader(stream))
            assert len(exported) == 134 and len({r["sample_id"] for r in exported}) == 134
            tp = np.array([[float(r[f"true_{a}"]) for a in ("L","a","b")] for r in exported])
            pp = np.array([[float(r[f"pred_{a}"]) for a in ("L","a","b")] for r in exported])
            np.testing.assert_allclose(np.linalg.norm(tp-pp,axis=1), [float(r["delta_e76"]) for r in exported], rtol=0, atol=1e-12)
            with domain_range_scale("reference"):
                np.testing.assert_allclose(delta_E_CIE2000(tp,pp,textiles=False), [float(r["delta_e00"]) for r in exported], rtol=0, atol=1e-12)
    changed = [rel for rel,sha in manifest.items() if not (WORKSPACE / rel).is_file() or digest(WORKSPACE / rel) != sha]
    if changed:
        write_json(out / "original_file_changes.json", changed)
        raise RuntimeError("Protected original files changed; inspect original_file_changes.json")
    verification = {"protected_original_files": len(manifest), "all_original_files_unchanged": True,
                    "archived_data_sha256": EXPECTED_DATA_SHA256, "split_sizes": [628,134,134],
                    "pair_overlaps": 0, "formal_split_ids_and_true_lab_match": True,
                    "formal_input_and_target_scalers_match_exactly": True,
                    "arithmetic_legacy_metrics_match_exactly": True,
                    "reference_cases": 34, "reference_max_absolute_error": float(np.max(np.abs(ref_actual-reference[:,6]))),
                    "reference_tolerance": 5e-5, "saved_checkpoint_reload_matches_predictions_exactly": True,
                    "exported_prediction_roundtrip_verified": True,
                    "checkpoint_selection_used_delta_e00": False,
                    "new_run_de76_and_de00_share_predictions": True}
    write_json(out / "verification.json", verification)
    lines = ["# Baseline 可复现性核查与 CIEDE2000 补充评价", "", f"运行 ID：`{run_id}`", "",
             "## 结论与实验身份", "",
             "两个学习型 baseline 的正式权重未找到，故调用归档脚本原有训练函数重新训练。模型定义、数据划分、损失、验证集 ΔE76 选择逻辑均未修改。",
             "以下 ΔE76 与 ΔE00 均由本次同一份预测计算；旧正式运行只提供 ΔE76 对照，不为其填入本次 ΔE00。",
             "CIELAB-mean 为无参数规则，原始 float32 汇总指标精确复现。学习型模型的新旧差异单列报告，不对不同运行做拼接。", "",
             f"数据来自归档项目的训练表，SHA-256：`{EXPECTED_DATA_SHA256}`。源表944行，监督组合896个，train/val/test=628/134/134。",
             "整体只设置一次 seed=42，按 optical-only → concatenation 顺序调用归档训练函数。额外预测与 checkpoint 重建均在两者训练完成后执行，避免改变第二个模型的随机数顺序。", "",
             f"当前运行环境：Python {environment['python']}，PyTorch {environment['torch']}，device={args.device}，CPU threads={environment['torch_threads']}。原始运行环境未记录，不能承诺跨版本或设备逐位复现。", "",
             "## 本次运行测试集：同一预测的两种指标", "",
             "| Baseline | 指标 | Mean | Median | P95 | <5：数量（比例） |", "|---|---|---:|---:|---:|---:|"]
    for name in NAMES:
        for metric, s in json_summaries[name]["test"]["paired_metrics"].items():
            lines.append(f"| {name} | {metric} | {s['mean']:.4f} | {s['median']:.4f} | {s['p95']:.4f} | {s['lt5_count']}/134（{s['lt5_percent']:.2f}%） |")
    lines += ["", "## 旧正式运行与本次运行：ΔE76 复现差异", "",
              "本表使用原脚本 float32 指标核对；上表使用保存的相同 Lab 以 float64 统一计算两种指标。精度差单独记录在CSV中。",
              "复现容差：Mean/Median/P95 的绝对差 ≤1e-5；<5比例允许差 ≤1e-10 个百分点。", "",
              "| Baseline | 统计项 | 旧正式 ΔE76 | 本次 ΔE76 | 新−旧 | 容差内 |", "|---|---|---:|---:|---:|---|"]
    for row in comparisons:
        if row["split"] == "test":
            lines.append(f"| {row['baseline']} | {row['statistic']} | {row['formal_old_run_de76']:.6f} | {row['new_run_legacy_de76']:.6f} | {row['new_minus_formal']:+.6f} | {'是' if row['within_declared_tolerance'] else '否'} |")
    lines += ["", "## 训练和权重", "", "| Baseline | 最佳epoch | 实际epochs | 旧正式最佳epoch | 参数量 |", "|---|---:|---:|---:|---:|"]
    for name in NAMES[1:]:
        r = trained_results[name]
        lines.append(f"| {name} | {r['best_epoch']} | {r['trained_epochs']} | {original_results[name]['best_epoch']} | {sum(p.numel() for p in models[name].parameters())} |")
    lines += ["", "每个学习型模型保存 `best.pt`、完整训练历史以及验证/测试逐样本预测。checkpoint 内含模型参数、结构参数、输入与目标 scaler、数据哈希、来源脚本哈希、seed状态和环境。它用于恢复最佳模型推理；不声称保存了最佳epoch对应的 optimizer/scheduler 断点状态。", "",
              "## 计算口径与验证", "",
              "- CIE76：原始 Lab 单位上的欧氏距离；CIEDE2000：kL=kC=kH=1，reference 数值域，textiles=False。",
              "- 每个指标的 <5 均按未四舍五入值严格计算。两种指标的数值5不代表相同感知容差，不能直接证明修复可接受性。",
              "- P95 使用线性插值；没有删除样本、后处理预测或按 ΔE00 重新选择模型。",
              "- 新训练结果保留原脚本 float32 ΔE76；双指标表从同一份保存 Lab 以 float64 复算，微小精度差不与重训差异混淆。",
              f"- 34组 Sharma 参考数据全部通过，最大绝对差 {verification['reference_max_absolute_error']:.8f}。",
              "- 保存的最佳 checkpoint 重新加载后预测逐位一致；导出的CSV再次读取后两种色差复算通过。",
              f"- {len(manifest)}个受保护原有文件经SHA-256复核，内容保持不变。", "",
              "参考数据来源：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt", "",
              "## 复现与文件", "",
              "运行 `run_audit.py --device cpu` 会创建一个新的独立运行目录，不覆盖本次结果。`inputs/` 保存数据与正式结果快照，`source_snapshot/` 保存实际调用的原始源码。",
              "`paired_test_metrics.csv` 为本次同预测双指标；`reproduction_vs_formal_de76.csv` 为新旧运行核对；`split_manifest.csv` 记录896个样本的划分、顺序、ID及数据哈希。",
              "`protocol.json`、`environment.json`、`optimizer_runtime_settings.json`、`verification.json` 提供配置、框架实际默认值与验证证据。", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "status.json", {"run_id": run_id, "status": "complete", "elapsed_seconds": round(time.monotonic()-started,2),
               "report": str(out / "REPORT.md"), "verification": verification})
    event("complete", output=str(out), report=str(out / "REPORT.md"), test_summaries={n:json_summaries[n]["test"]["paired_metrics"] for n in NAMES})


if __name__ == "__main__":
    main()
