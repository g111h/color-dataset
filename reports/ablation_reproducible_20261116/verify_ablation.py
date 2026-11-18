"""Independently reevaluate the completed five-seed CSP-Net ablation batch."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
FORMAL = WORK / 'experiments/formal/revision_round_20261116'
SNAPSHOT = FORMAL / 'comparison/source_snapshot/archive_project/src'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache/matplotlib')
sys.dont_write_bytecode = True
sys.path.insert(0, str(SNAPSHOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import t
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from color_mix.data import MixRecord
from color_mix.features import PigmentFeatureEncoder, StandardScaler
from color_mix.model import ResidualSymmetricMixNet

SEEDS = [0, 1, 2, 3, 42]
VARIANTS = {'cspnet': ('CSP-Net (full input)', None),
            'without_mesh': ('Without particle-size grade', 'mesh'),
            'without_dilution': ('Without dilution', 'dilution'),
            'without_pigment_property': ('Without pigment-property indicator', 'pigment_property')}
TRUE = ['true_L', 'true_a', 'true_b']
PRED = ['pred_L', 'pred_a', 'pred_b']
SOURCES = set()


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def inventory():
    result = {}
    for folder, directories, files in os.walk(WORK):
        directories[:] = [name for name in directories if not name.startswith('.') and name not in
                          {ROOT.name, 'cache', '__pycache__', 'node_modules'}]
        for name in files:
            path = Path(folder) / name
            result[path.relative_to(WORK).as_posix()] = sha(path)
    return result


def protect():
    initial = ROOT / 'audit/integrity_before.json'
    current = inventory()
    if not initial.exists():
        initial.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
        return
    before = json.loads(initial.read_text(encoding='utf-8'))
    result = {'protected_file_count': len(before),
              'changed_or_missing': [p for p, h in before.items() if current.get(p) != h],
              'new_files_in_existing_directories': sorted(set(current) - set(before)),
              'exclusions': 'hidden directories, cache, __pycache__, node_modules and this new output directory'}
    result['passed'] = not result['changed_or_missing'] and not result['new_files_in_existing_directories']
    write_json('audit/integrity_result.json', result)
    assert result['passed'], result
    return result


def source(path):
    SOURCES.add(path)
    return path


def read_json(path):
    return json.loads(source(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    return pd.read_csv(source(path), encoding='utf-8-sig', float_precision='round_trip')


def write_csv(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / name, index=False, encoding='utf-8-sig', float_format='%.17g')


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def markdown(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    if (ROOT / 'audit/integrity_before.json').exists():
        raise SystemExit('Historical report is protected. Rebuild with: python -B scripts/rebuild_report.py ablation --output reports/recomputed_ablation')
    for folder in ['audit', 'tables', 'predictions', 'latex']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    protect()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    driver_path = source(FORMAL / 'comparison/run_multiseed_driver.py')
    tree = ast.parse(driver_path.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and
             node.name in {'infer', 'numerical_metrics', 'check_selection'}]
    namespace = {'torch': torch, 'np': np, 'delta_E_CIE2000': delta_E_CIE2000,
                 'domain_range_scale': domain_range_scale}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(driver_path), 'exec'), namespace)
    infer = namespace['infer']
    metric_function = namespace['numerical_metrics']
    check_selection = namespace['check_selection']
    protocol = read_json(FORMAL / 'comparison/protocol.json')
    read_json(FORMAL / 'protocol.json')
    verification = read_json(FORMAL / 'verification.json')
    assert verification['completed_formal_trainings'] == 30
    frozen_path = FORMAL / 'comparison/inputs/archived_training_table.csv'
    assert sha(source(frozen_path)) == protocol['data_sha256']
    frozen = read_csv(frozen_path).set_index('Label')
    split = read_csv(FORMAL / 'comparison/split_manifest.csv')
    assert split.groupby('split').size().to_dict() == {'train': 628, 'val': 134, 'test': 134}
    assert split.sample_id.is_unique
    records = {}
    for label in ['train', 'val', 'test']:
        subset = split[split.split == label].sort_values('position')
        records[label] = [MixRecord(r.color_a, r.color_b,
                          frozen.loc[r.sample_id, ['L', 'a', 'b']].to_numpy(np.float32), r.sample_id)
                          for r in subset.itertuples()]
    per_seed_saved = read_csv(FORMAL / 'per_seed_metrics.csv')
    summary_saved = read_csv(FORMAL / 'ablation_comparison.csv')
    all_rows, run_audit, feature_audit, settings_audit = [], [], [], []
    full_features = {}
    full_args = {}
    full_options = {}
    for variant, (display, dropped) in VARIANTS.items():
        experiment = 'comparison' if variant == 'cspnet' else variant
        for seed in SEEDS:
            folder = FORMAL / experiment / 'runs/cspnet' / f'seed_{seed}'
            path = source(folder / 'best.pt')
            cp = torch.load(path, map_location='cpu', weights_only=False)
            config = read_json(folder / 'config.json')
            args = read_json(folder / 'resolved_training_args.json')
            result = read_json(folder / 'original_function_result.json')
            assert cp['data_sha256'] == protocol['data_sha256'] and cp['training_seed'] == seed
            assert cp['split_seed'] == 42 and cp['split_sizes'] == {'train': 628, 'val': 134, 'test': 134}
            assert config['training_seed'] == seed and config['split_seed'] == 42
            assert args['drop_input_feature'] == ([] if dropped is None else [dropped])
            assert args['lab_target_mode'] == 'direct' and args['output_mode'] == 'lab'
            if variant == 'cspnet':
                full_features[seed] = cp['encoder']['feature_names']
                full_args[seed] = args
                full_options[seed] = config['train_options']
            expected_features = [name for name in full_features[seed] if name != dropped]
            assert cp['encoder']['feature_names'] == expected_features
            assert config['train_options'] == full_options[seed]
            differences = sorted(k for k in set(args) | set(full_args[seed]) if args.get(k) != full_args[seed].get(k))
            assert set(differences) <= {'drop_input_feature', 'output_dir'}
            assert len(expected_features) == (107 if dropped is None else 106)
            assert all(f'pigment_C{i}' in expected_features for i in range(1, 13))
            best = check_selection(result, 'cspnet', config['train_options'])
            assert cp['best_epoch'] == result['best_epoch'] and cp['best_val_delta_e76'] == best
            model = ResidualSymmetricMixNet(**cp['model_kwargs'])
            model.load_state_dict(cp['model_state'], strict=True)
            encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
            scaler = StandardScaler.from_dict(cp['target_scaler'])
            fitted = StandardScaler.fit(np.stack([r.target_lab for r in records['train']]))
            for key in ['mean', 'std']:
                np.testing.assert_array_equal(getattr(scaler, key), getattr(fitted, key))
            saved_scaler = encoder.numeric_scaler.to_dict()
            encoder.fit_numeric_scaler(sorted({code for r in records['train'] for code in [r.color_a, r.color_b]}))
            for key in ['mean', 'std']:
                np.testing.assert_array_equal(saved_scaler[key], getattr(encoder.numeric_scaler, key))
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            assert parameters == (128067 if dropped is None else 128003)
            for split_name in ['val', 'test']:
                saved = read_csv(folder / f'predictions_{split_name}.csv')
                selected = records[split_name]
                assert saved.sample_id.tolist() == [r.label for r in selected]
                np.testing.assert_array_equal(saved[TRUE], np.stack([r.target_lab for r in selected]))
                assert saved.checkpoint_sha256.eq(sha(path)).all()
                assert saved.data_sha256.eq(protocol['data_sha256']).all()
                predicted = infer(model, 'cspnet', selected, encoder, scaler, None, config['train_options'])
                np.testing.assert_array_equal(predicted, saved[PRED].to_numpy())
                metrics, de76, de00 = metric_function(predicted, saved[TRUE])
                np.testing.assert_allclose(de76, saved.de76, atol=1e-10, rtol=0)
                np.testing.assert_allclose(de00, saved.de00, atol=1e-10, rtol=0)
                run_audit.append({'variant': variant, 'seed': seed, 'split': split_name, 'n': len(saved),
                                  'max_prediction_difference': float(np.abs(predicted - saved[PRED].to_numpy()).max()),
                                  'best_epoch': cp['best_epoch'], 'selection_replayed': True,
                                  'scalers_training_only': True, 'checkpoint_sha256': sha(path)})
                if split_name == 'test':
                    prior = per_seed_saved[(per_seed_saved.variant == variant) & (per_seed_saved.training_seed == seed)].iloc[0]
                    for metric, value in metrics.items():
                        np.testing.assert_allclose(value, prior[metric], atol=1e-10, rtol=0)
                    all_rows.append({'variant': variant, 'configuration': display, 'seed': seed,
                                     'n_test': 134, **metrics})
                    new_predictions = saved[['sample_id', 'color_a', 'color_b', *TRUE, *PRED, 'de76', 'de00']].copy()
                    new_predictions['source_checkpoint_sha256'] = sha(path)
                    write_csv(f'predictions/{variant}_seed_{seed}.csv', new_predictions)
            feature_audit.append({'variant': variant, 'seed': seed, 'dropped_feature': dropped,
                                  'n_features_per_state': len(expected_features), 'parameters': parameters,
                                  'retained_pigment_class_indicators': 12,
                                  'feature_names': json.dumps(expected_features),
                                  'checkpoint_file': path.relative_to(WORK).as_posix()})
            settings_audit.append({'variant': variant, 'seed': seed, 'argument_differences_from_full': '|'.join(differences),
                                   'same_training_options': True, 'validation_selection': cp['selection_metric'],
                                   'environment': json.dumps(cp['environment'])})
            print(f'Verified {variant}, seed {seed}', flush=True)
    frame = pd.DataFrame(all_rows)
    summaries, paired_rows, difference_summary = [], [], []
    for variant in VARIANTS:
        subset = frame[frame.variant == variant]
        for metric in metrics:
            values = subset[metric].to_numpy(float)
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            half = float(t.ppf(.975, 4) * sd / np.sqrt(5))
            old = summary_saved[(summary_saved.variant == variant) & (summary_saved.metric == metric)].iloc[0]
            np.testing.assert_allclose([mean, sd], [old['mean'], old.sample_sd], atol=1e-9, rtol=0)
            summaries.append({'variant': variant, 'configuration': VARIANTS[variant][0], 'metric': metric,
                              'mean': mean, 'sample_sd': sd, 'ci95_low': mean-half, 'ci95_high': mean+half,
                              'n_seeds': 5, 'n_test': 134})
    summary = pd.DataFrame(summaries)
    full = frame[frame.variant == 'cspnet'].set_index('seed')
    for variant in list(VARIANTS)[1:]:
        other = frame[frame.variant == variant].set_index('seed')
        for seed in SEEDS:
            paired_rows.append({'variant': variant, 'seed': seed,
                                'delta_mean_de76': float(other.loc[seed, 'de76_mean'] - full.loc[seed, 'de76_mean']),
                                'relative_increase_percent': float(100 * (other.loc[seed, 'de76_mean'] / full.loc[seed, 'de76_mean'] - 1))})
        for metric in metrics:
            delta = other.loc[SEEDS, metric].to_numpy() - full.loc[SEEDS, metric].to_numpy()
            mean, sd = float(delta.mean()), float(delta.std(ddof=1))
            half = float(t.ppf(.975, 4) * sd / np.sqrt(5))
            difference_summary.append({'variant': variant, 'metric': metric, 'paired_mean_difference': mean,
                                       'paired_difference_sd': sd, 'ci95_low': mean-half, 'ci95_high': mean+half})
    main_rows, display_rows = [], []
    full_mean = float(full.de76_mean.mean())
    for variant, (name, dropped) in VARIANTS.items():
        selected = summary[summary.variant == variant].set_index('metric')
        increase = float(selected.loc['de76_mean', 'mean'] - full_mean)
        percent = 100 * increase / full_mean
        row = {'variant': variant, 'configuration': name, 'removed_feature': dropped,
               'increase_mean_de76': increase, 'increase_percent': percent, 'n_seeds': 5, 'n_test': 134}
        cells = []
        for metric in ['de76_mean', 'de76_p95', 'mae_Lab', 'de00_mean']:
            row[metric] = float(selected.loc[metric, 'mean'])
            row[metric + '_sd'] = float(selected.loc[metric, 'sample_sd'])
            cells.append(f'{row[metric]:.3f} ± {row[metric + "_sd"]:.3f}')
        display_rows.append([name, *cells, '—' if dropped is None else f'+{increase:.3f} (+{percent:.2f}%)'])
        main_rows.append(row)
    write_csv('tables/per_seed_metrics.csv', all_rows)
    write_csv('tables/all_metrics_summary.csv', summaries)
    write_csv('tables/ablation_comparison.csv', main_rows)
    write_csv('tables/paired_seed_differences.csv', paired_rows)
    write_csv('tables/paired_difference_summary.csv', difference_summary)
    write_csv('audit/checkpoint_reevaluation.csv', run_audit)
    write_csv('audit/feature_definitions.csv', feature_audit)
    write_csv('audit/training_settings.csv', settings_audit)
    for path in SNAPSHOT.rglob('*.py'):
        source(path)
    write_csv('audit/source_manifest.csv', [{'source_file': p.relative_to(WORK).as_posix(), 'sha256': sha(p)} for p in sorted(SOURCES)])
    table_md = markdown(['Input configuration', 'Mean ΔE*ab', 'P95 ΔE*ab', 'MAE Lab', 'Mean ΔE00', 'Increase in mean ΔE*ab'], display_rows)
    (ROOT / 'tables/ablation_comparison.md').write_text(table_md + '\n', encoding='utf-8')
    tex = [r'\begin{table}[htbp]', r'\centering', r'\setlength{\tabcolsep}{6pt}',
           r'\caption{Performance of CSP-Net and its input-ablation variants on the fixed 134-sample held-out test set. Values are mean $\pm$ sample standard deviation across five training seeds.}',
           r'\label{tab:cspnet_ablation}', r'\begin{tabular}{@{}lcccc@{}}', r'\hline',
           r'Input configuration & Mean $\Delta E_{ab}^{*}$ & P95 $\Delta E_{ab}^{*}$ & $\mathrm{MAE}_{\mathrm{Lab}}$ & Increase in mean $\Delta E_{ab}^{*}$ \\', r'\hline']
    for row in main_rows:
        cells = [f'${row[m]:.3f} \\pm {row[m + "_sd"]:.3f}$' for m in ['de76_mean', 'de76_p95', 'mae_Lab']]
        increase = '--' if row['variant'] == 'cspnet' else f'${row["increase_mean_de76"]:+.3f}$ ({row["increase_percent"]:+.2f}\\%)'
        tex.append(row['configuration'] + ' & ' + ' & '.join(cells + [increase]) + r' \\')
    tex += [r'\hline', r'\end{tabular}', r'\par\smallskip',
            r'\begin{minipage}{\linewidth}\footnotesize Seeds were 0, 1, 2, 3, and 42 on the same 628/134/134 partition. Increases compare the five-seed mean errors with the full-input model. The third ablation removes the pigment-property indicator. Checkpoints were selected by validation mean $\Delta E_{ab}^{*}$.\end{minipage}', r'\end{table}']
    (ROOT / 'latex/ablation_table.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    percentages = [r['increase_percent'] for r in main_rows[1:]]
    paragraph = ('We assessed the contributions of three input features through ablation experiments using '
                 'five training seeds (0, 1, 2, 3, and 42) on the same 628/134/134 training/validation/test partition. '
                 'The remaining architecture and training settings were retained, with the input dimension adjusted '
                 'for each removed feature. Removing particle-size grade, dilution, and the pigment-property indicator '
                 f'increased the five-seed mean test-set $\\Delta E_{{ab}}^{{*}}$ by {percentages[0]:.2f}\\%, '
                 f'{percentages[1]:.2f}\\%, and {percentages[2]:.2f}\\%, respectively '
                 '(Table~\\ref{tab:cspnet_ablation}). Removing particle-size grade produced the largest '
                 'increase in P95 error, while removing dilution slightly reduced P95. '
                 'These differences describe training-seed averages on the fixed partition.\n')
    (ROOT / 'latex/ablation_paragraph.tex').write_text(paragraph, encoding='utf-8')
    integrity = protect()
    p95_deltas = {r['configuration']: r['de76_p95'] - main_rows[0]['de76_p95'] for r in main_rows[1:]}
    report = '# 5.64 可复现版本消融核验\n\n'
    report += '正式目录已包含完整模型与三个消融变体各五种子的训练，共 20 个相关 checkpoint。本次在独立目录重新加载全部权重，进行验证集和测试集推理。'
    report += '40 次推理与保存预测逐值一致，全部 9 项测试指标从预测重新计算，并与正式逐种子和汇总记录核对。训练历史的验证选模过程已重放，输入及目标缩放均核对训练集拟合。\n\n'
    report += table_md + '\n\n'
    report += '数值为五种子均值 ± 样本标准差（ddof=1）。同一固定测试集含 134 个组合，种子为 0、1、2、3、42。完整精度、种子均值的近似 Student t 95% 区间、逐种子差值及差值区间均保存在 tables。'
    report += '主表百分比由（消融五种子平均误差－完整模型五种子平均误差）/完整模型五种子平均误差计算，逐种子相对变化另外保留。\n\n'
    report += '第三项真实删减为 pigment_property，对应矿物/非矿物颜料属性二值指示变量。12 个颜料类别指示变量和全部实测光谱保留。'
    report += '完整模型每状态 107 维、128067 个参数，消融模型每状态 106 维、128003 个参数。其余训练参数与对应种子的完整模型一致，配置差异限定为 drop_input_feature 和 output_dir。\n\n'
    report += '旧段落中的 8.7–10.0% 需要依据本表更新。第三项应使用 pigment-property indicator 名称。P95 的实际变化如下。\n\n'
    report += '\n'.join(f'- {name} 的 P95 变化为 {delta:+.6f}。' for name, delta in p95_deltas.items()) + '\n\n'
    report += '各指标的种子差异与区间支持描述性报告。删减输入也改变了首层维度和初始化随机数使用，配对种子标签本身不能完全隔离单一特征的因果效应。'
    report += '本轮核验使用已有正式 CPU 环境，实际记录为 Python 3.10.9、PyTorch 2.13.0+cpu，相关完整环境保存在 audit/training_settings.csv。\n\n'
    report += f'本次新增训练次数为 0，复用了此前完成的 15 次消融训练及 5 次完整模型训练。所有新文件位于 {ROOT.name}。'
    report += f'最终保护清单的 {integrity["protected_file_count"]} 个既有文件 SHA-256 全部一致，保护范围排除隐藏目录及运行缓存，具体结果在 audit/integrity_result.json。\n'
    (ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
    (ROOT / 'README.md').write_text('# Reevaluate the formal CSP-Net ablations\n\nFrom the workspace root run\n\n'
        '```powershell\n.venv/Scripts/python.exe -B ablation_reproducible_20261116/verify_ablation.py\n```\n\n'
        'The script reads the completed fixed-split checkpoints and archived source snapshot. '
        'It verifies feature definitions, train-only scaling, validation checkpoint selection, exact saved-prediction reproduction '
        'and all nine test metrics. CSV files retain 17 significant digits. tables/ contains seed summaries and paired differences, '
        'predictions/ contains reevaluated test predictions, audit/ records provenance and integrity, '
        'and latex/ contains independent manuscript replacement fragments. REPORT.md describes interpretation and runtime.\n', encoding='utf-8')
    write_json('audit/completion.json', {'checkpoints_reevaluated': 20, 'split_inferences': 40,
               'all_predictions_exact': True, 'selection_replay_passed': True, 'feature_audit_passed': True,
               'same_test_ids_and_targets': True, 'n_test': 134, 'n_seeds': 5, 'new_training_runs': 0,
               'protected_files_unchanged': integrity['passed']})
    print(table_md)


if __name__ == '__main__':
    main()
