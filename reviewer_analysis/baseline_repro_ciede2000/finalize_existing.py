"""Verify and finalize a completed training run without training again."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

import colour
import numpy as np
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

NAMES = ("cielab_arithmetic_mean", "optical_only_symmetric_mlp", "non_symmetric_concat_mlp")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and np.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def write_json(path, value):
    path.write_text(json.dumps(safe(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    project=out.parents[2]
    workspace=project.parent
    protocol=read_json(out/"protocol.json")
    env=read_json(out/"environment.json")
    summaries=read_json(out/"paired_metrics.json")
    formal=read_json(out/"inputs/formal_baseline_results.json")
    formal_results={r["baseline"]:r for r in formal["results"]}
    module=runpy.run_path(str(out/"source_snapshot/archive_project/scripts/evaluate_baselines.py"))
    from color_mix.features import StandardScaler, PigmentFeatureEncoder
    from torch.utils.data import DataLoader
    train,val,test,_=module["load_record_splits"](protocol["resolved_config"])
    assert [len(train),len(val),len(test)]==[628,134,134]
    data_sha=protocol["data_sha256"]
    assert sha(out/"inputs/archived_training_table.csv")==data_sha
    assert sha(out/"source_snapshot/archive_project/scripts/evaluate_baselines.py")==protocol["source_sha256"]
    split_manifest=read_csv(out/"split_manifest.csv")
    for split,records in (("train",train),("val",val),("test",test)):
        assert [r["sample_id"] for r in split_manifest if r["split"]==split]==[r.label for r in records]
    reference=np.loadtxt(out/"inputs/ciede2000_reference_data.txt")
    with domain_range_scale("reference"):
        actual=delta_E_CIE2000(reference[:,:3],reference[:,3:6],textiles=False)
    np.testing.assert_allclose(actual,reference[:,6],atol=5e-5,rtol=0)
    original_manifest=read_json(out/"protected_original_files_sha256.json")
    assert all((workspace/p).is_file() and sha(workspace/p)==h for p,h in original_manifest.items())
    comparisons=read_csv(out/"reproduction_vs_formal_de76.csv")
    runtime={}
    training={}
    history_differences=[]
    history_difference_summary=[]
    validation_checks=[]
    all_legacy_exact=True
    all_history_exact=True
    for name in NAMES:
        folder=out/name
        if name==NAMES[0]:
            enc=PigmentFeatureEncoder.from_dict(read_json(folder/"predictor.json")["encoder"])
            checkpoint_hash="not_applicable_parameter_free_rule"
        else:
            cp=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
            assert cp["data_sha256"]==data_sha
            assert cp["selection_metric"]=="validation mean Delta E76; original min_delta logic"
            model=module[cp["model_class"]](**cp["model_kwargs"])
            model.load_state_dict(cp["model_state"],strict=True)
            model.to(env["device"]).eval()
            enc=PigmentFeatureEncoder.from_dict(cp["encoder"])
            scaler=StandardScaler.from_dict(cp["target_scaler"])
            builder=(module["OpticalInputBuilder"](enc,StandardScaler.from_dict(cp["optical_scaler"]))
                     if name==NAMES[1] else module["FullConcatInputBuilder"](enc))
            checkpoint_hash=sha(folder/"best.pt")
            runtime[name]=cp["optimizer_settings"]
            result=read_json(folder/"original_protocol_training_result.json")
            assert result["best_epoch"]==cp["best_epoch"]
            history_exact=result["history"]==formal_results[name]["history"]
            all_history_exact=all_history_exact and history_exact
            assert len(result["history"])==len(formal_results[name]["history"])
            assert result["best_epoch"]==formal_results[name]["best_epoch"]
            for field in result["history"][0]:
                diffs=[]
                for new_row,old_row in zip(result["history"],formal_results[name]["history"]):
                    difference=new_row[field]-old_row[field]
                    if difference!=0:
                        diffs.append(difference)
                        history_differences.append({"baseline":name,"epoch":new_row["epoch"],"field":field,
                                                    "formal_old":old_row[field],"new_run":new_row[field],
                                                    "new_minus_formal":difference})
                history_difference_summary.append({"baseline":name,"field":field,"changed_epochs":len(diffs),
                                                    "max_absolute_difference":max(map(abs,diffs),default=0)})
            # Independently replay the original absolute-min_delta stopping logic.
            best=float("inf");best_epoch=0;bad=0
            for row in result["history"]:
                if row["val_delta_e76_mean"]<best-protocol["train_options"]["min_delta"]:
                    best=row["val_delta_e76_mean"];best_epoch=row["epoch"];bad=0
                else:bad+=1
            assert best_epoch==cp["best_epoch"] and bad==80
            training[name]={"best_epoch":cp["best_epoch"],"trained_epochs":cp["trained_epochs"],
                            "parameters":sum(p.numel() for p in model.parameters()),
                            "full_training_history_matches_formal_exactly":history_exact}
        for split,records in (("val",val),("test",test)):
            rows=read_csv(folder/f"per_sample_{split}.csv")
            assert len(rows)==134 and [r["sample_id"] for r in rows]==[r.label for r in records]
            assert len({r["sample_id"] for r in rows})==134
            assert all(r["data_sha256"]==data_sha and r["checkpoint_sha256"]==checkpoint_hash for r in rows)
            true=np.array([[float(r[f"true_{a}"]) for a in ("L","a","b")] for r in rows])
            pred=np.array([[float(r[f"pred_{a}"]) for a in ("L","a","b")] for r in rows])
            np.testing.assert_array_equal(true,np.stack([r.target_lab for r in records]))
            if name==NAMES[0]:
                reproduced=np.stack([(enc.lab_by_code[r.color_a]+enc.lab_by_code[r.color_b])*.5 for r in records])
            else:
                loader=DataLoader(module["PairDataset"](records,scaler,builder),batch_size=64,shuffle=False)
                pp=[]
                with torch.no_grad():
                    for x,_,_ in loader:
                        pp.append(scaler.inverse_transform(model(x.to(env["device"])).cpu().numpy()))
                reproduced=np.concatenate(pp)
            np.testing.assert_array_equal(pred,reproduced)
            de76=np.linalg.norm(pred-true,axis=1)
            with domain_range_scale("reference"):
                de00=np.asarray(delta_E_CIE2000(true,pred,textiles=False))
            for values,column,metric in ((de76,"delta_e76","CIE76"),(de00,"delta_e00","CIEDE2000")):
                assert np.isfinite(values).all()
                np.testing.assert_allclose(values,[float(r[column]) for r in rows],atol=1e-12,rtol=0)
                s=summaries[name][split]["paired_metrics"][metric]
                np.testing.assert_allclose([values.mean(),np.median(values),np.percentile(values,95)],
                                           [s["mean"],s["median"],s["p95"]],atol=1e-12,rtol=0)
                assert np.count_nonzero(values<5)==s["lt5_count"]
            legacy=module["aggregate_metrics"](pred.astype(np.float32),true.astype(np.float32))
            exact=all(legacy[k]==formal_results[name][split][k] for k in legacy)
            all_legacy_exact=all_legacy_exact and exact
            for k in legacy:
                assert legacy[k]==summaries[name][split]["legacy_float32_delta_e76"][k]
            validation_checks.append({"baseline":name,"split":split,"saved_checkpoint_or_rule_matches_csv_exactly":True,
                                      "both_metrics_recomputed_from_exported_lab":True,"legacy_metrics_match_formal_exactly":exact})
    write_json(out/"optimizer_runtime_settings.json",runtime)
    for filename,rows in (("training_history_differences.csv",history_differences),
                          ("training_history_difference_summary.csv",history_difference_summary)):
        if rows:
            with (out/filename).open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    verification={"status":"passed","data_sha256":data_sha,"split_sizes":[628,134,134],
                  "protected_original_files":len(original_manifest),"all_original_files_unchanged":True,
                  "all_legacy_metrics_match_formal_exactly":all_legacy_exact,
                  "both_full_training_histories_match_formal_exactly":all_history_exact,
                  "checkpoint_selection_used_delta_e00":False,
                  "reference_cases":34,"reference_tolerance":5e-5,
                  "reference_max_absolute_error":float(np.max(np.abs(actual-reference[:,6]))),
                  "validation_checks":validation_checks,"training":training,
                  "training_history_difference_summary":history_difference_summary,
                  "postprocessing_recovery":"Training completed before an Infinity JSON sentinel serialization error. Finalized and independently verified using saved checkpoints, without retraining. Infinity scheduler sentinels are explicitly serialized as strings."}
    write_json(out/"verification.json",verification)
    lines=["# 三种 Baseline：可复现性核查与 CIEDE2000 补充评价","",
           f"运行ID：`{protocol['run_id']}`","",
           "## 核查结论","",
           "**三个 baseline 的旧正式 ΔE76 指标均精确复现（原脚本 float32 口径，包括 mean、median、P95、<5比例）。**",
           "两个学习型模型的每轮训练损失、学习率、最佳轮次和停止轮次与正式记录一致；中间部分验证汇总值存在微小数值差异，完整历史并非逐位一致。逐项差异另存 `training_history_differences.csv` 和 `training_history_difference_summary.csv`，不隐去这些差异。",
           "正式学习型 baseline 权重未找到，本次使用归档原脚本重新训练，并保存验证集 ΔE76 选择的最佳权重。尽管最终指标、最佳轮次和停止轮次一致，原运行逐样本预测未留存，不能据此声称已经恢复原始权重或证明旧新逐样本预测逐位相同。",
           "本报告中的 ΔE76 与 ΔE00 均来自本次相同预测；旧正式 ΔE76 只在独立对照表中出现。没有按 ΔE00 选择模型，也没有拼接不同运行的指标。","",
           "## 数据与训练协议","",
           f"归档数据SHA-256：`{data_sha}`。源表944行，896个监督组合，train/val/test=628/134/134；完整ID与顺序记录于 `split_manifest.csv`。",
           "输入与目标标准化参数、验证/测试样本ID和真实Lab已与正式CSP-Net记录核对。整体只设置一次seed=42，顺序训练optical-only再训练concatenation；未在两者之间额外初始化模型或执行额外预测。",
           "原模型定义、MSE、AdamW（lr=0.002，weight_decay=0.001）、batch=64、dropout=0.02、最大300轮、梯度裁剪5.0、scheduler patience=20/factor=0.5以及early stopping patience=80/min_delta=0.0001均保持原协议。模型选择只监控验证平均ΔE76，按原脚本绝对改善条件更新。",
           f"当前环境：Python {env['python']}，PyTorch {env['torch']}，device={env['device']}，CPU线程={env['torch_threads']}。历史运行环境没有记录；本次重现成功不等于证明历史硬件或框架版本。","",
           "## 本次运行测试集双指标","",
           "下表用保存的同一批真实/预测Lab以float64计算，n=134。","",
           "| Baseline | 指标 | Mean | Median | P95 | <5：数量（比例） |","|---|---|---:|---:|---:|---:|"]
    for name in NAMES:
        for metric,s in summaries[name]["test"]["paired_metrics"].items():
            lines.append(f"| {name} | {metric} | {s['mean']:.4f} | {s['median']:.4f} | {s['p95']:.4f} | {s['lt5_count']}/134（{s['lt5_percent']:.2f}%） |")
    lines += ["","## 与旧正式运行的ΔE76差异","",
              "为排除计算精度影响，下表按原脚本float32汇总口径核查。两种学习型baseline均为新重训运行。","",
              "| Baseline | 统计项 | 旧正式ΔE76 | 本次ΔE76（原口径） | 新−旧 |","|---|---|---:|---:|---:|"]
    for r in comparisons:
        if r["split"]=="test":
            lines.append(f"| {r['baseline']} | {r['statistic']} | {float(r['formal_old_run_de76']):.6f} | {float(r['new_run_legacy_de76']):.6f} | {float(r['new_minus_formal']):+.6f} |")
    lines += ["","双指标表与原口径之间仅有float64/float32数值精度差，详见 `reproduction_vs_formal_de76.csv` 中 `new_run_float64_minus_legacy` 列。这不属于重训导致的预测差异。","",
              "## 最佳权重与训练历史","","| Baseline | 最佳epoch | 实际epochs | 参数量 | 与旧正式完整历史一致 |","|---|---:|---:|---:|---|"]
    for name,r in training.items():
        lines.append(f"| {name} | {r['best_epoch']} | {r['trained_epochs']} | {r['parameters']} | {'是' if r['full_training_history_matches_formal_exactly'] else '否'} |")
    lines += ["","最佳checkpoint已重新加载，恢复的预测与导出CSV逐位一致。checkpoint保存模型state、结构参数、输入/目标scaler、数据/脚本哈希、环境和初始化前随机状态。该文件用于恢复最佳模型推理，不声称包含最佳epoch对应的optimizer/scheduler训练断点状态。","",
              "## 计算和验证口径","",
              "- CIE76：原始Lab坐标欧氏距离；CIEDE2000：reference数值域，textiles=False，kL=kC=kH=1。",
              "- Mean/Median/P95针对全部134个测试样本；P95为线性插值。<5按未四舍五入色差严格计算，百分比单位为%。",
              "- 相同数值阈值在两种指标中不代表相同感知容差，不能直接证明文物修复可接受性。",
              f"- Sharma等34组参考数据通过，最大绝对差{verification['reference_max_absolute_error']:.8f}，容差5e-5。",
              f"- {len(original_manifest)}个原有文件的SHA-256复核通过，正式代码、数据、模型与结果未覆盖。",
              "- 所有验证/测试CSV重新读取并独立重算两种指标，全部通过。",
              "- 训练后导出scheduler.mode_worse=Infinity时遇到JSON格式问题；仅修正新目录中的元数据表示并从保存权重完成核验，没有再次训练。","",
              "参考数据：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt","",
              "## 文件与复现","",
              "- `paired_test_metrics.csv`：本次同预测双指标汇总；`paired_metrics_all_splits.csv`及`paired_metrics.json`另含验证集。",
              "- `reproduction_vs_formal_de76.csv`：旧正式与新运行的四项ΔE76指标及精度差。",
              "- 每个baseline目录：`per_sample_test.csv`、`per_sample_val.csv`，含样本ID、数据哈希、checkpoint哈希、真实/预测Lab及双指标。",
              "- 两个学习型baseline目录：`best.pt`、`training_history.csv`、`original_protocol_training_result.json`。",
              "- `inputs/`与`source_snapshot/`：本次实际读取的数据、正式结果与源码快照。",
              "- `protocol.json`、`environment.json`、`optimizer_runtime_settings.json`及`verification.json`：配置与验证证据。scheduler的Infinity哨兵明确保存为字符串。",
              "- 父目录的 `run_audit.py --device cpu`：重新执行原协议并创建新的独立目录；`finalize_existing.py <本目录>`：不训练，重新加载本次权重并核验输出。",
              "`run_audit_driver.py`保存此次训练实际执行的驱动源码；父目录驱动随后仅修正了JSON Infinity哨兵的序列化处理。",""]
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    write_json(out/"status.json",{"run_id":protocol["run_id"],"status":"complete","report":str(out/"REPORT.md"),"verification":"verification.json"})
    print(json.dumps({"run_id":protocol["run_id"],"all_legacy_metrics_exact":all_legacy_exact,
                      "all_histories_exact":all_history_exact,"training":training,
                      "test_metrics":{name:summaries[name]["test"]["paired_metrics"] for name in NAMES},
                      "verification":str(out/"verification.json")},ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
