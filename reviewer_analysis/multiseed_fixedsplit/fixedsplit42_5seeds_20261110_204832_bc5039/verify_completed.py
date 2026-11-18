"""Read-only, independent verification of a completed fixed-split seed batch."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from scipy.stats import t


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    frame=pd.read_csv(out/"per_seed_test_metrics.csv",encoding="utf-8-sig",float_precision="round_trip")
    summary=pd.read_csv(out/"mean_sd_summary.csv",encoding="utf-8-sig",float_precision="round_trip")
    protocol=json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    manifest=pd.read_csv(out/"split_manifest.csv",encoding="utf-8-sig")
    expected_ids=manifest.loc[manifest.split.eq("test"),"sample_id"].tolist()
    metrics=["mae_Lab","de76_mean","de76_median","de76_p95","de76_lt5_percent",
             "de00_mean","de00_median","de00_p95","de00_lt5_percent"]
    seeds=set(protocol["training_seeds"])
    assert seeds=={0,1,2,3,42} and len(frame)==15 and len(summary)==27
    assert not frame.duplicated(["model","training_seed"]).any()
    assert frame.split_seed.eq(42).all() and frame.test_count.eq(134).all()
    assert set(frame.data_sha256)=={protocol["data_sha256"]}
    baseline_options=protocol["baseline_train_options"]
    formal=torch.load(out/"inputs/formal_cspnet_reference.pt",map_location="cpu",weights_only=False)
    truths=[]
    checkpoint_hashes=[]
    for row in frame.to_dict("records"):
        folder=out/Path(row["checkpoint"]).parent
        cp_path=folder/"best.pt"
        assert hashlib.sha256(cp_path.read_bytes()).hexdigest()==row["checkpoint_sha256"]
        cp=torch.load(cp_path,map_location="cpu",weights_only=False)
        assert cp["training_seed"]==row["training_seed"] and cp["split_seed"]==42
        assert cp["data_sha256"]==protocol["data_sha256"]
        assert cp["train_options"]==baseline_options
        assert cp["environment"]["device"]=="cpu"
        assert cp["best_epoch"]==row["best_epoch"]
        assert cp["trained_epochs"]==row["trained_epochs"]<=300
        assert cp["optimizer_runtime"]["optimizer_defaults"]["lr"]==.002
        assert cp["optimizer_runtime"]["optimizer_defaults"]["weight_decay"]==.001
        for field in ("mean","std"):
            np.testing.assert_array_equal(cp["target_scaler"][field],formal["target_scaler"][field])
            np.testing.assert_array_equal(cp["encoder"]["numeric_scaler"][field],formal["encoder"]["numeric_scaler"][field])
        expected_parameters={"cspnet":128067,"optical_only_symmetric_mlp":53315,"non_symmetric_concat_mlp":35971}
        assert row["parameters"]==expected_parameters[row["model"]]
        if row["model"]=="cspnet":
            assert cp["model_config"]==formal["model_config"]
            assert cp["model_config"]["pair_hidden_dim"]==128
            assert cp["training_args"]["seed"]==row["training_seed"]
            assert cp["training_args"]["split_seed"]==42
            allowed_changes={"lab_csv","train_csv","rules_csv","extra_rules_csv","seed","split_seed","device","output_dir"}
            for key,value in formal["training_args"].items():
                if key not in allowed_changes:
                    assert cp["training_args"][key]==value,key
        initial=torch.load(folder/"rng_before_model_initialization.pt",map_location="cpu",weights_only=False)
        expected_rng=torch.Generator().manual_seed(int(row["training_seed"])).get_state()
        assert torch.equal(initial["torch_cpu"],expected_rng)
        predictions=pd.read_csv(folder/"predictions_test.csv",encoding="utf-8-sig",float_precision="round_trip")
        assert predictions.sample_id.tolist()==expected_ids
        assert predictions.training_seed.eq(row["training_seed"]).all()
        assert predictions.split_seed.eq(42).all() and predictions.sample_id.is_unique
        true=predictions[["true_L","true_a","true_b"]].to_numpy(float)
        pred=predictions[["pred_L","pred_a","pred_b"]].to_numpy(float)
        truths.append(true)
        de76=np.sqrt(np.sum((pred-true)**2,axis=1))
        with domain_range_scale("reference"):
            de00=np.asarray(delta_E_CIE2000(pred,true,textiles=False),float)
        np.testing.assert_allclose(de76,predictions.de76,rtol=0,atol=1e-12)
        np.testing.assert_allclose(de00,predictions.de00,rtol=0,atol=1e-12)
        calculated={"mae_Lab":float(np.mean(np.abs(pred-true)))}
        for prefix,values in [("de76",de76),("de00",de00)]:
            calculated.update({prefix+"_mean":float(np.mean(values)),prefix+"_median":float(np.median(values)),
                prefix+"_p95":float(np.percentile(values,95,method="linear")),prefix+"_lt5_percent":float(np.mean(values<5)*100)})
        for key in metrics:
            np.testing.assert_allclose(row[key],calculated[key],rtol=0,atol=1e-12)
        checkpoint_hashes.append(row["checkpoint_sha256"])
    assert len(set(checkpoint_hashes))==15
    for truth in truths:
        np.testing.assert_array_equal(truth,truths[0])
    for model in frame.model.unique():
        sub=frame[frame.model.eq(model)]
        assert set(sub.training_seed)==seeds
        for metric in metrics:
            values=sub[metric].to_numpy(float)
            mean=float(sum(values)/5)
            sd=float(np.sqrt(sum((x-mean)**2 for x in values)/4))
            half=float(t.ppf(.975,4)*sd/np.sqrt(5))
            saved=summary[summary.model.eq(model)&summary.metric.eq(metric)].iloc[0]
            np.testing.assert_allclose([saved["mean"],saved.sample_sd,saved.ci95_low,saved.ci95_high],
                                      [mean,sd,mean-half,mean+half],rtol=0,atol=1e-12)
    protected=json.loads((out/"protected_original_files_sha256.json").read_text(encoding="utf-8"))
    workspace=out.parents[3]
    for relative,digest in protected.items():
        assert hashlib.sha256((workspace/relative).read_bytes()).hexdigest()==digest,relative
    print(json.dumps({"status":"passed","independent_runs":15,"training_seeds":sorted(seeds),
        "shared_test_sample_ids":134,"verified_test_metric_values":135,"verified_mean_sd_ci_rows":27,
        "all_initial_torch_rng_states_match_training_seeds":True,"unique_checkpoint_files":15,
        "protected_original_files_unchanged":len(protected)},indent=2))


if __name__=="__main__":
    main()
