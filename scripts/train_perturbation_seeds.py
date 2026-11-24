"""Run sample-wise reflectance perturbations with paired CSP-Net CUDA training."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import colour
import numpy as np
import pandas as pd
import torch
from colour.utilities import domain_range_scale

from summarize_five_seed import PRED, TRUE, align_predictions, metrics, sha
from train_ablation_seeds import (
    PROJECT, REFERENCE, SEEDS, SIZES, check_selection, current_environment,
    evaluate_checkpoint, read_csv, read_json, train_one, write_csv, write_json,
)

LEGACY = PROJECT / "experiments/sensitivity/spectral_perturbation_20261117"
LEVELS = (0, 1, 3, 5)
MC_REPLICATES = 100
MASTER_SEED = 20261117
WAVELENGTHS = np.arange(360, 781)


def coefficients(percent, count, scenario, index):
    seed = np.random.SeedSequence([MASTER_SEED, scenario, percent, index])
    return np.random.default_rng(seed).uniform(-percent / 100, percent / 100, count)


def perturbed_lab(reflectance, epsilon, basis, whitepoint):
    scaled = reflectance * (1 + epsilon[:, None])
    clipped = (scaled < 0) | (scaled > 1)
    with domain_range_scale("reference"):
        xyz = np.clip(scaled, 0, 1) @ basis
        lab = np.asarray(colour.XYZ_to_Lab(xyz / 100, illuminant=whitepoint), dtype=float)
    return lab, int(clipped.sum()), int(clipped.any(axis=1).sum())


def run_monte_carlo(output, data, manifest, levels):
    from color_mix.spectrum_lab import reflectance_to_lab

    legacy_input = LEGACY / "inputs/verified_spectra.npz"
    with np.load(legacy_input, allow_pickle=False) as legacy:
        ids = legacy["sample_ids"].tolist()
        basis = legacy["xyz_basis"]
        previous_lab = legacy["lab_base"]
        expected_spectra = legacy["reflectance"]
        np.testing.assert_array_equal(legacy["wavelengths"], WAVELENGTHS)
    mixtures = data.loc[data.Label.str.contains("+", regex=False)]
    assert len(ids) == len(set(ids)) == len(mixtures) == 896
    assert mixtures.Label.tolist() == ids and set(manifest.sample_id) == set(ids)
    raw = mixtures[[f"{w}nm_reflectance" for w in WAVELENGTHS]].to_numpy(float)
    baseline = mixtures[[f"{w}nm_baseline" for w in WAVELENGTHS]].to_numpy(float)
    assert np.isfinite(raw).all() and np.isfinite(baseline).all() and (baseline > 0).all()
    reflectance = raw / baseline
    assert ((reflectance >= 0) & (reflectance <= 1)).all()
    np.testing.assert_allclose(reflectance, expected_spectra, rtol=0, atol=1e-15)
    observer = "CIE 1931 2 Degree Standard Observer"
    whitepoint = colour.CCS_ILLUMINANTS[observer]["D65"]
    lab, _, _ = perturbed_lab(reflectance, np.zeros(len(ids)), basis, whitepoint)
    np.testing.assert_allclose(lab, previous_lab, rtol=0, atol=1e-9)
    true = mixtures[["L", "a", "b"]].to_numpy(float)
    label_error = float(np.linalg.norm(lab - true, axis=1).max())
    assert label_error < 1e-7
    check_indices = np.linspace(0, len(ids) - 1, 20, dtype=int)
    with warnings.catch_warnings(record=True) as caught, domain_range_scale("reference"):
        direct = np.stack([reflectance_to_lab(WAVELENGTHS, reflectance[i], illuminant="D65",
                                             observer=observer, smooth=False) for i in check_indices])
    converter_error = float(np.abs(lab[check_indices] - direct).max())
    assert converter_error < 1e-9, converter_error
    epsilon_array = np.empty((len(levels), MC_REPLICATES, len(ids)))
    rows = []
    for index, percent in enumerate(levels):
        for replicate in range(MC_REPLICATES):
            epsilon = coefficients(percent, len(ids), 1, replicate)
            epsilon_array[index, replicate] = epsilon
            predicted, channels, samples = perturbed_lab(reflectance, epsilon, basis, whitepoint)
            values, _, _ = metrics(predicted, lab)
            rows.append({"percent": percent, "mc": replicate, "n_samples": len(ids),
                         "clipped_channels": channels, "clipped_samples": samples, **values})
    expected = read_csv(LEGACY / "target_perturbation_results.csv")
    expected = expected.loc[expected.group.eq("All")].reset_index(drop=True)
    frame = pd.DataFrame(rows)
    reproduced = frame.loc[frame.percent.isin(LEVELS)]
    np.testing.assert_array_equal(reproduced[["percent", "mc", "n_samples"]], expected[["percent", "mc", "n_samples"]])
    np.testing.assert_allclose(reproduced[["de76_mean", "de00_mean"]], expected[["de76_mean", "de00_mean"]],
                               rtol=0, atol=1e-9)
    write_csv(output / "target_monte_carlo.csv", frame)
    np.savez_compressed(output / "inputs/monte_carlo_coefficients.npz", percent=levels,
                        sample_ids=np.asarray(ids, dtype=str), epsilon=epsilon_array)
    write_json(output / "spectral_verification.json", {
        "ensemble_samples": len(ids), "replicates_per_level": MC_REPLICATES,
        "frozen_xyz_basis_sha256": sha(legacy_input), "wavelength_grid_nm": [360, 780, 1],
        "unperturbed_label_max_delta_e76": label_error, "direct_converter_max_abs_lab": converter_error,
        "legacy_mc_reproduced": True, "warnings": sorted({str(w.message) for w in caught}),
    })
    return ids, reflectance, basis, whitepoint


def tensor_hash(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_condition(trainer, output, percent, seed, reference, initial_hash, data, manifest, splits, relocated):
    folder = output / "runs" / f"p{percent}" / f"seed_{seed}"
    ids, reflectance, basis, whitepoint = data
    train, val, test, tables = splits
    positions_by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    positions = [positions_by_id[record.label] for record in train]
    epsilon = coefficients(percent, len(train), 2, seed)
    original = np.stack([record.target_lab for record in train])
    perturbed, channels, samples = perturbed_lab(reflectance[positions], epsilon, basis, whitepoint)
    updated = perturbed.astype(np.float32) if percent else original.copy()
    noisy_train = [replace(record, target_lab=label) for record, label in zip(train, updated)]
    source_args = reference["training_args"]
    args = source_args | relocated | {"output_dir": str(folder)}
    archive_loader = trainer._load_record_splits
    trainer._load_record_splits = lambda unused: (noisy_train, val, test, tables)
    try:
        train_one(trainer, folder, args)
    finally:
        trainer._load_record_splits = archive_loader
    targets = pd.DataFrame(original, columns=["original_L", "original_a", "original_b"])
    targets[["perturbed_L", "perturbed_a", "perturbed_b"]] = updated
    targets.insert(0, "epsilon", epsilon)
    targets.insert(0, "sample_id", [record.label for record in train])
    write_csv(folder / "training_targets.csv", targets)
    checkpoint_path = folder / "best.pt"
    checkpoint_hash = sha(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    initial = torch.load(folder / "initial_model_state.pt", map_location="cpu", weights_only=True)
    assert tensor_hash(initial) == initial_hash, (percent, seed, "initialization drift")
    assert checkpoint["model_config"] == reference["model_config"]
    assert checkpoint["encoder"] == reference["encoder"]
    assert checkpoint["split_sizes"] == SIZES
    saved_args = checkpoint["training_args"]
    assert saved_args == args, (percent, seed, "training configuration drift")
    result = read_json(folder / "metrics.json")
    check_selection(checkpoint, result)
    out_predictions, parameters = evaluate_checkpoint(
        checkpoint, {"train": noisy_train, "val": val, "test": test}, args)
    assert parameters == 128067
    per_split = {}
    for split, records in (("val", val), ("test", test)):
        sample_ids = [record.label for record in records]
        true = np.stack([record.target_lab for record in records]).astype(float)
        predictions = out_predictions[split]
        current, de76, de00 = metrics(predictions, true)
        np.testing.assert_allclose(current["de76_mean"], result[split]["delta_e76_mean"], rtol=0, atol=5e-6)
        frame = pd.DataFrame(true, columns=TRUE)
        frame[PRED] = predictions
        frame.insert(0, "sample_id", sample_ids)
        frame.insert(0, "split", split)
        frame.insert(0, "split_seed", 42)
        frame.insert(0, "training_seed", seed)
        frame.insert(0, "percent", percent)
        frame["de76"], frame["de00"] = de76, de00
        path = folder / f"predictions_{split}.csv"
        write_csv(path, frame)
        saved = align_predictions(read_csv(path), manifest, sample_ids, true, seed, split=split)
        np.testing.assert_array_equal(saved[PRED], predictions)
        per_split[split] = current
    training_shift, _, _ = metrics(updated.astype(float), original.astype(float))
    return {"percent": percent, "training_seed": seed, "split_seed": 42, "n_train": len(train), "n_test": len(test),
            "best_epoch": checkpoint["best_epoch"], "trained_epochs": len(result["history"]),
            "validation_de76_mean": per_split["val"]["de76_mean"], "checkpoint_sha256": checkpoint_hash,
            "checkpoint": str(checkpoint_path.relative_to(output)),
            "training_targets_sha256": sha(folder / "training_targets.csv"),
            "initial_parameters_sha256": initial_hash, "clipped_channels": channels, "clipped_samples": samples,
            "training_target_de76_mean": training_shift["de76_mean"],
            "training_target_de00_mean": training_shift["de00_mean"], **per_split["test"]}


def reuse_training_runs(base_run, output, reference, environment):
    status = read_json(base_run / "status.json")
    protocol = read_json(base_run / "protocol.json")
    levels = tuple(protocol["levels_percent"])
    assert status["status"] == "complete" and status["completed_trainings"] == len(levels) * len(SEEDS)
    assert tuple(protocol["training_seeds"]) == SEEDS and protocol["split_seed"] == 42
    assert protocol["split_sizes"] == SIZES and Path(protocol["reference"]).resolve() == reference
    assert protocol["master_seed"] == MASTER_SEED and protocol["mc_replicates_per_level"] == MC_REPLICATES
    previous_env = read_json(base_run / "environment.json")
    assert environment == previous_env, "The new runs must use the prior training environment."
    rows = read_csv(base_run / "per_seed_metrics.csv")
    assert list(zip(rows.percent, rows.training_seed)) == [(level, seed) for level in levels for seed in SEEDS]
    protected = {base_run / name: sha(base_run / name) for name in (
        "protocol.json", "environment.json", "status.json", "per_seed_metrics.csv", "target_monte_carlo.csv",
    )}
    for row in rows.itertuples():
        checkpoint = base_run / row.checkpoint
        assert sha(checkpoint) == row.checkpoint_sha256
        assert sha(checkpoint.with_name("training_targets.csv")) == row.training_targets_sha256
        for name in ("best.pt", "training_targets.csv", "predictions_test.csv", "predictions_val.csv"):
            artifact = checkpoint.with_name(name)
            protected[artifact] = sha(artifact)
    shutil.copytree(base_run / "runs", output / "runs")
    return levels, rows.to_dict("records"), protected


def run(output, reference, base_run=None, additional_level=None):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    environment = current_environment()
    config = read_json(reference / "protocol.json")
    assert tuple(config["training_seeds"]) == SEEDS and config["split_seed"] == 42
    assert config["train_val_test_sizes"] == list(SIZES.values())
    bundle = Path(config["archived_input_bundle"])
    hashes = read_json(bundle / "input_source_hashes.json")
    inputs = ("archived_training_table.csv", "split_manifest.csv", "rules_0.csv", "rules_1.csv")
    frozen = [f"inputs/{name}" for name in inputs]
    frozen.extend(name for name in hashes if name.startswith(("source/", "vendor/tqdm/")))
    assert hashes["inputs/archived_training_table.csv"] == config["data_sha256"]
    assert hashes["inputs/split_manifest.csv"] == config["split_manifest_sha256"]
    protected = {bundle / name: hashes[name] for name in frozen}
    rows = []
    if base_run is None:
        levels = new_levels = LEVELS
    else:
        prior_levels = read_json(base_run / "protocol.json")["levels_percent"]
        if additional_level in prior_levels:
            raise ValueError(f"The {additional_level}% level is already present.")
        prior_levels, rows, prior_protection = reuse_training_runs(base_run, output, reference, environment)
        levels = tuple(sorted((*prior_levels, additional_level)))
        new_levels = (additional_level,)
        protected.update(prior_protection)
    reused = len(rows)
    planned = len(levels) * len(SEEDS)
    references, initial_hashes = {}, {}
    for seed in SEEDS:
        folder = reference / "runs" / f"seed_{seed}"
        status = read_json(folder / "status.json")
        assert status["status"] == "complete"
        assert status["checkpoint_sha256"] == sha(folder / "best.pt")
        for name in ("best.pt", "initial_model_state.pt", "predictions_test.csv", "status.json", "environment.json"):
            protected[folder / name] = sha(folder / name)
        references[seed] = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        initial = torch.load(folder / "initial_model_state.pt", map_location="cpu", weights_only=True)
        initial_hashes[seed] = tensor_hash(initial)
    assert len(set(initial_hashes.values())) == len(SEEDS)
    for path in (reference / "protocol.json", reference / "per_seed_metrics.csv",
                 LEGACY / "inputs/verified_spectra.npz", LEGACY / "target_perturbation_results.csv"):
        protected[path] = sha(path)
    for name in frozen:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / name, destination)
        assert sha(destination) == hashes[name], name
    sys.path[:0] = [str(output / "source/src"), str(output / "vendor")]
    from color_mix import train as trainer

    previous_environment = read_json(reference / "runs/seed_42/environment.json")
    write_json(output / "protocol.json", {
        "training_seeds": list(SEEDS), "split_seed": 42, "split_sizes": SIZES,
        "levels_percent": levels, "master_seed": MASTER_SEED, "mc_replicates_per_level": MC_REPLICATES,
        "coefficient_seed_vector": ["master_seed", "scenario", "percent", "replicate_or_training_seed"],
        "scenarios": {"1": "all 896 mixtures for target-color sensitivity", "2": "training labels only"},
        "reference": str(reference), "reference_gpu": previous_environment["gpu_name"],
        "control_policy": "All conditions including 0% were trained in the same recorded CUDA environment.",
        "prior_run": str(base_run) if base_run else None, "new_levels_percent": new_levels,
        "source_hashes": {name: hashes[name] for name in frozen},
        "protected_files": {str(path): digest for path, digest in protected.items()},
        "script_sha256": sha(Path(__file__)),
    })
    write_json(output / "environment.json", environment)
    manifest = read_csv(output / "inputs/split_manifest.csv")
    assert manifest.sample_id.is_unique
    table = output / "inputs/archived_training_table.csv"
    data = run_monte_carlo(output, read_csv(table), manifest, levels)
    if base_run:
        previous_mc = read_csv(base_run / "target_monte_carlo.csv")
        current_mc = read_csv(output / "target_monte_carlo.csv").loc[lambda frame: frame.percent.isin(prior_levels)]
        pd.testing.assert_frame_equal(current_mc.reset_index(drop=True), previous_mc,
                                      check_dtype=False, rtol=0, atol=1e-12)
    print(f"Monte Carlo complete. Verified {len(levels) * MC_REPLICATES} target-color simulations.", flush=True)
    relocated = {"train_csv": str(table), "lab_csv": str(table), "rules_csv": str(output / "inputs/rules_0.csv"),
                 "extra_rules_csv": [str(output / "inputs/rules_1.csv")], "split_seed": 42}
    splits = trainer._load_record_splits(argparse.Namespace(**(references[42]["training_args"] | relocated)))
    for split, records in zip(SIZES, splits):
        assert len(records) == SIZES[split]
        assert [record.label for record in records] == manifest.loc[manifest.split.eq(split), "sample_id"].tolist()
    for percent in new_levels:
        for seed in SEEDS:
            start = time.monotonic()
            print(f"Starting {percent}% seed {seed} ({len(rows) + 1 - reused}/{planned - reused} new runs).", flush=True)
            row = train_condition(trainer, output, percent, seed, references[seed], initial_hashes[seed],
                                  data, manifest, splits, relocated)
            row["elapsed_seconds"] = time.monotonic() - start
            write_json(output / "runs" / f"p{percent}" / f"seed_{seed}" / "completed.json", row)
            rows.append(row)
            write_csv(output / "per_seed_metrics.csv", pd.DataFrame(rows).sort_values(["percent", "training_seed"]))
            write_json(output / "status.json", {"status": "running", "completed_trainings": len(rows),
                                                 "planned_trainings": planned, "reused_trainings": reused,
                                                 "new_trainings": len(rows) - reused})
            print(f"Verified {percent}% seed {seed}: ΔE76 {row['de76_mean']:.4f}, ΔE00 {row['de00_mean']:.4f}.",
                  flush=True)
    assert all(sha(path) == expected for path, expected in protected.items())
    assert all(sha(output / name) == hashes[name] for name in frozen)
    write_json(output / "status.json", {"status": "complete", "completed_trainings": len(rows),
                                         "planned_trainings": planned, "predictions_verified": 2 * len(rows),
                                         "reused_trainings": reused, "new_trainings": len(rows) - reused,
                                         "same_seed_initializations_verified": True,
                                         "validation_selection_verified": True,
                                         "training_only_scalers_verified": True,
                                         "immutable_sources_verified": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, help="Reuse a completed run when adding one perturbation level.")
    parser.add_argument("--additional-level", type=int, help="New perturbation bound in percent.")
    args = parser.parse_args()
    if (args.base_run is None) != (args.additional_level is None):
        parser.error("--base-run and --additional-level must be used together.")
    if args.additional_level is not None and not 0 < args.additional_level <= 100:
        parser.error("--additional-level must be between 1 and 100.")
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "preparing", "completed_trainings": 0})
    try:
        run(output, args.reference.resolve(), args.base_run.resolve() if args.base_run else None, args.additional_level)
    except BaseException as error:
        status = read_json(output / "status.json")
        write_json(output / "status.json", status | {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
