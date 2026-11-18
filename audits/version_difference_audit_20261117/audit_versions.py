"""Read-only source/checkpoint audit with outputs confined to this directory."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
FORMAL = WORK / 'experiments/formal/revision_round_20261116'
CONTROL = WORK / 'reviewer_analysis/cuda_seed42_controlled_audit/seed42_env_20261110_211306'
PREVIOUS = WORK / 'reviewer_analysis/multiseed_fixedsplit/fixedsplit42_5seeds_20261110_204832_bc5039'
spec = importlib.util.spec_from_file_location('ablation_verifier', WORK / 'reports/ablation_reproducible_20261116/verify_ablation.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
helper.ROOT = ROOT
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache/matplotlib')
np, pd, torch = helper.np, helper.pd, helper.torch
sha = helper.sha
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from color_mix.features import PigmentFeatureEncoder, StandardScaler
from color_mix.model import ResidualSymmetricMixNet
from color_mix.data import MixRecord

SOURCES = set()


def read_json(path):
    SOURCES.add(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    SOURCES.add(path)
    return pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip')


def checkpoint(path):
    SOURCES.add(path)
    return torch.load(path, map_location='cpu', weights_only=False)


def csv(name, data):
    pd.DataFrame(data).to_csv(ROOT / name, index=False, encoding='utf-8-sig', float_format='%.17g')


def main():
    (ROOT / 'audit').mkdir(parents=True, exist_ok=True)
    helper.protect()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    driver = FORMAL / 'comparison/run_multiseed_driver.py'
    SOURCES.add(driver)
    nodes = [n for n in ast.parse(driver.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef)
             and n.name in {'infer', 'numerical_metrics', 'check_selection'}]
    namespace = {'np': np, 'torch': torch, 'delta_E_CIE2000': delta_E_CIE2000,
                 'domain_range_scale': domain_range_scale}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(driver), 'exec'), namespace)
    infer, metrics = namespace['infer'], namespace['numerical_metrics']
    protocol = read_json(FORMAL / 'comparison/protocol.json')
    frozen_path = FORMAL / 'comparison/inputs/archived_training_table.csv'
    assert sha(frozen_path) == protocol['data_sha256']
    frozen = read_csv(frozen_path).set_index('Label')
    split = read_csv(FORMAL / 'comparison/split_manifest.csv')
    test = split[split.split == 'test'].sort_values('position')
    records = [MixRecord(r.color_a, r.color_b, frozen.loc[r.sample_id, ['L', 'a', 'b']].to_numpy(np.float32), r.sample_id)
               for r in test.itertuples()]
    latest = read_csv(FORMAL / 'per_seed_metrics.csv')
    previous = read_csv(PREVIOUS / 'per_seed_test_metrics.csv')
    old_saved = read_csv(FORMAL / 'comparison/inputs/formal_cspnet_test_predictions.csv')
    assert len(old_saved) == 134
    assert 'sample_id' in old_saved or 'label' in old_saved
    old_id = 'sample_id' if 'sample_id' in old_saved else 'label'
    old_saved = old_saved.set_index(old_id).loc[test.sample_id]
    np.testing.assert_array_equal(old_saved[['true_L', 'true_a', 'true_b']], np.stack([r.target_lab for r in records]))
    assert old_saved.index.tolist() == test.sample_id.tolist()
    variants = {'cspnet': 'aaa_final', 'without_mesh': 'aaa_ablation_drop_mesh_step5',
                'without_dilution': 'aaa_ablation_drop_dilution_step5',
                'without_pigment_property': 'aaa_ablation_drop_pigment_property_step5'}
    configurations, arguments, scalers, old_evaluations, decomposition, differences = [], [], [], [], [], []
    metadata_differences = []
    old_means = {}
    old_full_names = None
    for variant, folder_name in variants.items():
        old_path = WORK / 'outputs' / folder_name / 'best.pt'
        new_folder = FORMAL / ('comparison' if variant == 'cspnet' else variant) / 'runs/cspnet/seed_42'
        old = checkpoint(old_path)
        new = checkpoint(new_folder / 'best.pt')
        old_result = read_json(old_path.parent / 'metrics.json')
        new_result = read_json(new_folder / 'original_function_result.json')
        old_names, new_names = old['encoder']['feature_names'], new['encoder']['feature_names']
        if old_full_names is None:
            old_full_names = old_names
        assert old_names == new_names
        assert old['model_config'] == new['model_config']
        options = new['train_options']
        namespace['check_selection'](old_result, 'cspnet', options)
        namespace['check_selection'](new_result, 'cspnet', options)
        assert old['best_epoch'] == old_result['best_epoch']
        assert new['best_epoch'] == new_result['best_epoch']
        for key in sorted(set(old['training_args']) | set(new['training_args'])):
            a, b = old['training_args'].get(key), new['training_args'].get(key)
            if a != b:
                arguments.append({'variant': variant, 'argument': key, 'old_value': json.dumps(a, ensure_ascii=False),
                                  'new_value': json.dumps(b, ensure_ascii=False)})
        for name in ['target_scaler', 'numeric_scaler']:
            a = old[name] if name == 'target_scaler' else old['encoder'][name]
            b = new[name] if name == 'target_scaler' else new['encoder'][name]
            for key in ['mean', 'std']:
                diff = float(np.abs(np.asarray(a[key]) - np.asarray(b[key])).max())
                scalers.append({'variant': variant, 'scaler': name, 'component': key, 'max_abs_difference': diff})
                assert diff == 0
        for key in ['lab_by_code', 'spectrum_by_code', 'spectrum_wavelengths']:
            assert old['encoder'][key] == new['encoder'][key]
        old_encoder = PigmentFeatureEncoder.from_dict(old['encoder'])
        new_encoder = PigmentFeatureEncoder.from_dict(new['encoder'])
        for code, metadata in old['encoder']['metadata_by_code'].items():
            peer = new['encoder']['metadata_by_code'][code]
            for key in sorted(set(metadata) | set(peer)):
                if metadata.get(key) != peer.get(key):
                    metadata_differences.append({'variant': variant, 'state': code, 'field': key,
                                                 'old_value': metadata.get(key), 'new_value': peer.get(key)})
            if code in old_encoder.lab_by_code:
                np.testing.assert_array_equal(old_encoder.encode_one(code)['numeric'], new_encoder.encode_one(code)['numeric'])
        model = ResidualSymmetricMixNet(**new['model_kwargs'])
        model.load_state_dict(old['model_state'], strict=True)
        encoder = PigmentFeatureEncoder.from_dict(old['encoder'])
        scaler = StandardScaler.from_dict(old['target_scaler'])
        pred = infer(model, 'cspnet', records, encoder, scaler, None, options)
        values, _, _ = metrics(pred, np.stack([r.target_lab for r in records]))
        old_mean = float(old_result['test']['delta_e76_mean'])
        old_means[variant] = old_mean
        if variant == 'cspnet':
            saved_mean = float(np.linalg.norm(old_saved[['pred_L', 'pred_a', 'pred_b']].to_numpy() -
                               old_saved[['true_L', 'true_a', 'true_b']].to_numpy(), axis=1).mean())
            saved_lab_difference = float(np.abs(pred - old_saved[['pred_L', 'pred_a', 'pred_b']].to_numpy()).max())
            assert abs(values['de76_mean'] - saved_mean) < 1e-5
        else:
            saved_lab_difference = None
        old_evaluations.append({'variant': variant, 'old_saved_float32_mean_de76': old_mean,
                                'old_checkpoint_reinference_mean_de76': values['de76_mean'],
                                'old_checkpoint_reinference_mean_de00': values['de00_mean'],
                                'max_lab_difference_from_saved': saved_lab_difference,
                                'old_checkpoint_sha256': sha(old_path)})
        configurations.append({'variant': variant, 'old_features': json.dumps(old_names),
                               'new_features': json.dumps(new_names), 'same_features': True,
                               'same_model_config': True,
                               'old_drop_input_feature': json.dumps(old['training_args'].get('drop_input_feature')),
                               'new_drop_input_feature': json.dumps(new['training_args'].get('drop_input_feature')),
                               'old_best_epoch': old['best_epoch'], 'new_best_epoch': new['best_epoch'],
                               'old_trained_epochs': len(old_result['history']), 'new_trained_epochs': len(new_result['history']),
                               'old_device_argument': old['training_args']['device'], 'new_device_argument': new['training_args']['device'],
                               'original_execution_source_hash': 'unavailable',
                               'old_input_dimension': len(old_names), 'new_input_dimension': len(new_names)})
        for index in range(min(len(old_result['history']), len(new_result['history']))):
            a, b = old_result['history'][index], new_result['history'][index]
            differences.append({'variant': variant, 'epoch': index+1,
                                'old_train_loss': a['train_mse_normalized'], 'new_train_loss': b['train_mse_normalized'],
                                'old_val_mean_de76': a['val']['delta_e76_mean'], 'new_val_mean_de76': b['val']['delta_e76_mean']})
    for variant in list(variants)[1:]:
        new_full = float(latest[latest.variant == 'cspnet'].de76_mean.mean())
        new_ablation = float(latest[latest.variant == variant].de76_mean.mean())
        full_shift = new_full - old_means['cspnet']
        ablation_shift = new_ablation - old_means[variant]
        delta_old = old_means[variant] - old_means['cspnet']
        delta_new = new_ablation - new_full
        assert abs((delta_new - delta_old) - (ablation_shift - full_shift)) < 1e-12
        decomposition.append({'variant': variant, 'old_single_seed_ablation_mean': old_means[variant],
                              'new_five_seed_ablation_mean': new_ablation, 'ablation_absolute_shift': ablation_shift,
                              'old_full_mean': old_means['cspnet'], 'new_full_mean': new_full, 'full_absolute_shift': full_shift,
                              'old_ablation_difference': delta_old, 'new_ablation_difference': delta_new,
                              'ablation_difference_change': delta_new-delta_old})
    seed_identity = []
    for name in ['cspnet', 'optical_only_symmetric_mlp', 'non_symmetric_concat_mlp']:
        a = previous[(previous.model == name) & (previous.training_seed == 42)].iloc[0]
        b = latest[(latest.variant == name) & (latest.training_seed == 42)].iloc[0]
        old_pred = read_csv(PREVIOUS / 'runs' / name / 'seed_42/predictions_test.csv')
        new_pred = read_csv(FORMAL / 'comparison/runs' / name / 'seed_42/predictions_test.csv')
        np.testing.assert_array_equal(old_pred[['pred_L', 'pred_a', 'pred_b']], new_pred[['pred_L', 'pred_a', 'pred_b']])
        seed_identity.append({'model': name, 'previous_seed42_mean_de76': a.de76_mean,
                              'current_seed42_mean_de76': b.de76_mean,
                              'saved_predictions_exactly_identical': True})
    code_rows = []
    for path in (FORMAL / 'comparison/source_snapshot/archive_project/src/color_mix').glob('*.py'):
        peer = CONTROL / 'source/src/color_mix' / path.name
        archive = WORK / 'archive/reproduction/color-dataset_reproduce_520_currentcode_olddata/src/color_mix' / path.name
        for other in [peer, archive]:
            SOURCES.update([path, other])
            code_rows.append({'file': path.name, 'comparison_file': other.relative_to(WORK).as_posix(),
                              'same_sha256': sha(path) == sha(other)})
    assert all(row['same_sha256'] for row in code_rows)
    controlled_verification = read_json(CONTROL / 'verification.json')
    controlled_runs = read_csv(CONTROL / 'training_run_comparison.csv')
    trajectory = read_csv(CONTROL / 'trajectory_difference_summary.csv')
    for path in [CONTROL / 'REPORT.md', CONTROL / 'MANUSCRIPT_NOTE_EN.md', FORMAL / 'REPORT.md']:
        SOURCES.add(path)
        path.read_text(encoding='utf-8')
    environment = read_json(FORMAL / 'comparison/environment.json')
    assert controlled_verification['cpu213_history_and_final_metrics_exactly_match_previous_cpu_batch']
    assert controlled_verification['original_cuda_training_replayed'] is False
    csv('audit/old_new_configurations.csv', configurations)
    csv('audit/argument_differences.csv', arguments)
    csv('audit/scaler_comparison.csv', scalers)
    csv('audit/metadata_text_differences.csv', metadata_differences)
    csv('audit/source_comparison.csv', code_rows)
    csv('audit/training_trajectory.csv', differences)
    csv('old_checkpoint_reevaluation.csv', old_evaluations)
    csv('ablation_difference_decomposition.csv', decomposition)
    csv('seed42_result_identity.csv', seed_identity)
    csv('audit/source_manifest.csv', [{'source_file': p.relative_to(WORK).as_posix(), 'sha256': sha(p)} for p in sorted(SOURCES)])
    integrity = helper.protect()
    report = '# 新旧版本差异只读审计\n\n'
    report += '旧正式全输入单次结果为 5.199316（seed=42）。当前正式 seed=42 为 5.712732，五种子均值为 5.643428。此前 CPU 批次与当前对应 seed 的保存预测逐值一致。'
    report += '5.7127 属于当前五种子中的 seed=42，5.6434 属于同一配置五种子均值。optical-only 对应 seed=42 的 6.819819 也在两轮一致。\n\n'
    report += '## 已核对的相同条件\n\n'
    report += '旧新四个配置的 model_config、输入特征名称及顺序、单状态 Lab/光谱和波长网格均相同，输入和目标标准化的 mean/std 逐值相同。所有单状态实际编码后的 numeric 向量也逐值相同。'
    report += 'C11 配方文本已统一为“胭脂”，与版本迭代确认一致。实际输入编码核对一致。'
    report += '旧保存完整模型预测与当前冻结测试 134 个 ID 及 float32 目标一致，旧完整模型权重在当前冻结记录上重新推理仍约为 5.1993。'
    report += '现存归档代码与正式快照及受控审计所用源码哈希相同，冻结数据哈希为 ' + protocol['data_sha256'] + '。'
    report += '历史实际执行源码及训练输入的不可变运行哈希未随旧 checkpoint 保存，现存归档一致性仍需要与历史运行身份区分。\n\n'
    report += '## 旧表第三项命名\n\n'
    report += '旧 aaa_ablation_drop_pigment_property_step5 的 test mean=5.650052547，匹配旧表 5.6501。其 training_args 和 model_config 均记录仅删除 pigment_property。'
    report += '新版本也仅删除该变量，新旧特征列表完全一致，12 个 pigment_C1–pigment_C12 均保留。旧表 category--ratio encoding 名称与实际权重定义不符。'
    report += '因此第三项的删减定义相同。此前未核查旧权重就将命名差异理解为定义变化的表述需据本审计修正。\n\n'
    report += '## 差值变化\n\n'
    report += '| Variant | Old single-run mean | New five-seed mean | Old effect | New effect |\n|---|---:|---:|---:|---:|\n'
    for row in decomposition:
        report += f'| {row["variant"]} | {row["old_single_seed_ablation_mean"]:.6f} | {row["new_five_seed_ablation_mean"]:.6f} | {row["old_ablation_difference"]:+.6f} | {row["new_ablation_difference"]:+.6f} |\n'
    report += '\n消融差值变化恒等于消融误差变化减去完整模型误差变化，该算术分解逐项通过。'
    report += '单次历史结果与新五种子均值的差异同时包含运行条件及统计口径因素，算术分解不能确定训练性能差异的原因。\n\n'
    report += '## 训练与选模\n\n'
    report += '旧完整模型 best epoch=69、训练149轮，当前 seed=42 best epoch=52、训练132轮。旧新历史均按验证平均 ΔE76 与 min_delta=0.0001、patience=80 重放选模并通过。'
    report += '历史训练轨迹在第1轮已经不同，选中的 checkpoint 随之不同。已保存的证据支持数值训练轨迹差异，未发现按测试选模或色差计算造成 0.5134 差距的证据。'
    report += '旧 checkpoint 仅记录 device=cuda，新配置实际使用 CPU。旧初始参数/RNG、首批训练张量、精确 Python/PyTorch/CUDA/cuDNN 构建及当时源码版本未完整保存，因果定位仍缺少这些条件。\n\n'
    report += '## 此前受控实验的实际证据\n\n'
    report += '已有受控审计使用两套 CPU 软件构建做过训练。PyTorch 2.13.0+cpu 重复训练与前一 CPU 记录132轮历史及最终指标完全一致，均为5.712731838。'
    report += '2.9.1+cpu 对照得到5.738210201，初始化参数、首批张量和AdamW默认参数与2.13对照匹配。'
    report += '这说明 CPU 软件构建条件可影响轨迹，原 CUDA 与 CPU 差距仍未被因果分解。原 CUDA 环境没有复跑记录。'
    report += '旧权重在两套CPU构建上推理约5.199317，支持旧权重推理结果。\n\n'
    report += '## 对消融解释的影响\n\n'
    report += '新消融效应较小不能直接推出特征不重要。粒度与稀释度的 CIEDE2000 变化很小，宜描述数值变化及种子变异。'
    report += '当前可报告固定流程五种子结果，并明确新旧训练差异仍未完全解释。新版本内部 checkpoint/预测复现与历史训练等价性是两项不同证据。\n\n'
    report += f'本次新增训练次数为0，重新评估4个旧 checkpoint。既有文件保护核验通过，共 {integrity["protected_file_count"]} 个文件，排除环境和运行缓存，详见 audit/integrity_result.json。'
    report += '\n'
    (ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
