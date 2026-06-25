# -*- coding: utf-8 -*-
"""
颜料数据集 - 成分参与混合的色彩贡献趋势分析 v4
结构适配版：读取 data_analysis/训练集_集成总表.csv 与 data/编号规则.csv，输出到 data_image/
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

# ===================== 0. 绘图配置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 严格路径定位 =====================
# 脚本位于 data_process，所以上一级就是项目根目录
CURRENT_DIR = Path(__file__).resolve().parent 
PROJECT_ROOT = CURRENT_DIR.parent

# 定位读取与输出目录
DATA_DIR = PROJECT_ROOT / 'data'
DATA_ANALYSIS_DIR = PROJECT_ROOT / 'data_analysis'
OUTPUT_DIR = PROJECT_ROOT / 'data_image'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"📂 项目根目录: {PROJECT_ROOT}")
print(f"📥 数据读取目录: {DATA_DIR}")
print(f"📥 分析表读取目录: {DATA_ANALYSIS_DIR}")
print(f"📤 图片输出目录: {OUTPUT_DIR}")

# ===================== 常量与配色 =====================
MINERAL_CODES   = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']
PLANT_CODES     = ['C8', 'C9', 'C10']
COMPOSITE_CODES = ['C11', 'C12']

COMPOSITE_RATIO       = {1: 0.20, 2: 0.40, 3: 0.60, 4: 0.80}
COMPOSITE_RATIO_LABEL = {1: '1:4', 2: '2:3', 3: '3:2', 4: '4:1'}

COLOR_L_CI95 = '#A8C8E8'; COLOR_L_CI68 = '#5A9EC8'; COLOR_L_MEAN = '#3A7FB5'; COLOR_L_PURE = '#0B2D5B'; COLOR_L_SC = '#7BAFD4'
COLOR_C_CI95 = '#F2C4A8'; COLOR_C_CI68 = '#E08055'; COLOR_C_MEAN = '#C0582A'; COLOR_C_PURE = '#7A1500'; COLOR_C_SC = '#E8A07A'

# ===================== 2. 万能表格读取器 =====================
def load_dataset(directory, keyword):
    for ext in ["*.csv", "*.xlsx", "*.xls"]:
        for file_path in directory.glob(ext):
            if keyword in file_path.name:
                print(f"📄 成功匹配: {file_path.name}")
                if file_path.suffix == '.csv':
                    for enc in ['utf-8-sig', 'gbk', 'utf-8']:
                        try:
                            df = pd.read_csv(file_path, encoding=enc)
                            df.columns = df.columns.str.strip() # 深度清洗表头空格
                            return df
                        except UnicodeDecodeError:
                            continue
                else:
                    df = pd.read_excel(file_path)
                    df.columns = df.columns.str.strip()
                    return df
    raise FileNotFoundError(f"❌ 致命错误：在 '{directory.name}' 未找到包含 '{keyword}' 的表！")

# ===================== 3. 数据处理 =====================
print("\n" + "=" * 60)
df       = load_dataset(DATA_ANALYSIS_DIR, "训练集_集成总表")
df_rules = load_dataset(DATA_DIR, "编号规则")

def col_get(row, *names, default=np.nan):
    for n in names:
        if n in row.index and pd.notna(row[n]):
            return row[n]
    return default

def parse_concentration(val):
    if pd.isna(val): return np.nan
    if isinstance(val, (int, float)): return float(val) * 100 if float(val) <= 1.0 else float(val)
    s = str(val).strip().replace(' ', '')
    if s.endswith('%'):
        try: return float(s[:-1])
        except ValueError: pass
    if ':' in s:
        try: a, b = s.split(':'); return float(a) / (float(a) + float(b)) * 100
        except ValueError: pass
    try: return float(s) * 100 if float(s) <= 1.0 else float(s)
    except ValueError: return np.nan

def parse_mesh(val):
    if pd.isna(val): return np.nan
    if isinstance(val, (int, float)): return float(val)
    s = re.sub(r'[^\d.]', '', str(val))
    return float(s) if s else np.nan

rules_dict = {}
for _, row in df_rules.iterrows():
    code = str(col_get(row, '编号')).strip()
    if not code or code == 'nan': continue
    rules_dict[code] = {
        '颜料类别': str(col_get(row, '颜料类别', default='')),
        '颜料名称': str(col_get(row, '颜料名称', default='')),
        '目数':     parse_mesh(col_get(row, '目数（#）', '目数(#)', '目数')),
        '浓度':     parse_concentration(col_get(row, '稀释度(颜料：稀释总液)', '稀释度(颜料:稀释总液)', '稀释度')),
    }

PATTERN = re.compile(r'C\d+-\d+')
df_agg = df.groupby('Label', as_index=False).agg({'L': 'mean', 'a': 'mean', 'b': 'mean', 'C(ab)': 'mean', 'H(ab)': 'mean'})
df_agg['成分']   = df_agg['Label'].apply(lambda x: list(dict.fromkeys(PATTERN.findall(str(x)))))
df_agg['是纯色'] = df_agg['成分'].apply(lambda x: len(x) == 1)

inv_index = {code: [] for code in rules_dict}
for idx, row in df_agg.iterrows():
    for c in row['成分']:
        if c in inv_index: inv_index[c].append(idx)

# ===================== 4. CI与绘图 =====================
def ci_stats(arr, confidence=0.95):
    a = np.asarray(arr, dtype=float); a = a[~np.isnan(a)]; n = len(a)
    if n == 0: return np.nan, np.nan, np.nan, 0
    if n == 1: return a[0], a[0], a[0], 1
    if n == 2: m = a.mean(); h = abs(a[1]-a[0])/2; return m, m-h, m+h, 2
    mean = a.mean(); se = stats.sem(a)
    t = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    return mean, mean - t * se, mean + t * se, n

def draw_metric_ax(ax, x_vals, sub_codes, pure_vals, blend_vals, ci95_lo, ci95_hi, ci68_lo, ci68_hi, mean_vals, 
                   color_ci95, color_ci68, color_mean, color_pure, color_sc, ylabel, marker, jitter_amp, rng):
    
    # 强制转换为 numpy 数组以防止索引报错
    x_vals = np.array(x_vals, dtype=float)
    pure_vals = np.array(pure_vals, dtype=float)
    
    # 散点云
    for sc, xv in zip(sub_codes, x_vals):
        if blend_vals[sc]:
            jx = xv + rng.uniform(-jitter_amp, jitter_amp, len(blend_vals[sc]))
            ax.scatter(jx, blend_vals[sc], color=color_sc, s=16, alpha=0.28, edgecolors='none', zorder=2)

    # CI 带
    fin95 = ~np.isnan(ci95_lo) & ~np.isnan(ci95_hi)
    if fin95.any(): ax.fill_between(x_vals[fin95], ci95_lo[fin95], ci95_hi[fin95], color=color_ci95, alpha=0.55, zorder=3, label='95% CI 带')
    fin68 = ~np.isnan(ci68_lo) & ~np.isnan(ci68_hi)
    if fin68.any(): ax.fill_between(x_vals[fin68], ci68_lo[fin68], ci68_hi[fin68], color=color_ci68, alpha=0.65, zorder=4, label='68% CI 带')

    # 均值
    fin_m = ~np.isnan(mean_vals)
    if fin_m.any(): ax.plot(x_vals[fin_m], mean_vals[fin_m], '--', color=color_mean, linewidth=2.0, alpha=0.90, zorder=5, label='混合参与均值')

    # 原色自身
    ok = ~np.isnan(pure_vals)
    if ok.any():
        ax.plot(x_vals[ok], pure_vals[ok], f'-{marker}', color=color_pure, linewidth=3.5, markersize=12, 
                markerfacecolor=color_pure, markeredgecolor='white', markeredgewidth=2.0, zorder=10, label='原色自身')
        for xv, pv in zip(x_vals[ok], pure_vals[ok]):
            ax.annotate(f'{pv:.1f}', xy=(xv, pv), xytext=(0, 13), textcoords='offset points', ha='center', fontsize=9.5, 
                        fontweight='bold', color=color_pure, bbox=dict(boxstyle='round,pad=0.22', facecolor='white', alpha=0.82, edgecolor='none'))

    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold', color=color_pure)
    ax.tick_params(axis='y', colors=color_pure)
    ax.spines['left'].set_color(color_pure)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    ax.set_axisbelow(True)
    return ax.get_legend_handles_labels()

def plot_one(main_code, x_type):
    sub_codes = [f'{main_code}-{i}' for i in range(1, 5) if f'{main_code}-{i}' in rules_dict]
    if not sub_codes: return

    def get_xv(sc):
        if x_type == '目数': return rules_dict[sc].get('目数', np.nan)
        if x_type == '浓度%': return rules_dict[sc].get('浓度', np.nan)
        if x_type == '混合比例': return COMPOSITE_RATIO.get(int(sc.split('-')[1]), np.nan)
        return np.nan

    x_vals = np.array([get_xv(sc) for sc in sub_codes], dtype=float)
    valid  = ~np.isnan(x_vals)
    if valid.sum() < 2: return

    sub_codes = [sc for sc, v in zip(sub_codes, valid) if v]
    x_vals = x_vals[valid]; order = np.argsort(x_vals)
    sub_codes = [sub_codes[i] for i in order]; x_vals = x_vals[order]

    pure_L, pure_C, blend_L, blend_C = ({sc: [] for sc in sub_codes} for _ in range(4))
    for sc in sub_codes:
        for idx in inv_index.get(sc, []):
            row = df_agg.loc[idx]
            if row['是纯色'] and row['成分'][0] == sc:
                pure_L[sc].append(row['L']); pure_C[sc].append(row['C(ab)'])
            else:
                blend_L[sc].append(row['L']); blend_C[sc].append(row['C(ab)'])

    def build_ci(d):
        m, l95, h95, l68, h68 = [], [], [], [], []
        for sc in sub_codes:
            mn, ll95, hh95, _ = ci_stats(d[sc], 0.95)
            _,  ll68, hh68, _ = ci_stats(d[sc], 0.68)
            m.append(mn); l95.append(ll95); h95.append(hh95); l68.append(ll68); h68.append(hh68)
        return (np.array(m), np.array(l95), np.array(h95), np.array(l68), np.array(h68))

    Lmean, Ll95, Lh95, Ll68, Lh68 = build_ci(blend_L)
    Cmean, Cl95, Ch95, Cl68, Ch68 = build_ci(blend_C)

    L_pure_arr = np.array([np.nanmean(pure_L[sc]) if pure_L[sc] else np.nan for sc in sub_codes])
    C_pure_arr = np.array([np.nanmean(pure_C[sc]) if pure_C[sc] else np.nan for sc in sub_codes])

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 14), dpi=150, sharex=True, gridspec_kw={'hspace': 0.10, 'height_ratios': [1, 1]})
    
    info = rules_dict[sub_codes[0]]
    span = (x_vals.max() - x_vals.min()) if x_vals.max() > x_vals.min() else 1.0
    jitter_amp = span * 0.018
    rng = np.random.default_rng(42)

    h1, l1 = draw_metric_ax(ax_top, x_vals, sub_codes, L_pure_arr, blend_L, Ll95, Lh95, Ll68, Lh68, Lmean,
                            COLOR_L_CI95, COLOR_L_CI68, COLOR_L_MEAN, COLOR_L_PURE, COLOR_L_SC, 'L*  (明度)', 'o', jitter_amp, rng)
    ax_top.legend(h1, l1, loc='best', fontsize=9.5, framealpha=0.92, ncol=2)
    ax_top.set_title(f"{main_code}  {info['颜料名称']}（{info['颜料类别']}）  ·  成分参与混合的色彩贡献趋势\n"
                     f"实线圆点 = 原色自身  ·  CI 带 + 散点云 = 含该成分的所有混合配方", fontsize=13, fontweight='bold', pad=14)

    h2, l2 = draw_metric_ax(ax_bot, x_vals, sub_codes, C_pure_arr, blend_C, Cl95, Ch95, Cl68, Ch68, Cmean,
                            COLOR_C_CI95, COLOR_C_CI68, COLOR_C_MEAN, COLOR_C_PURE, COLOR_C_SC, 'C*(ab)  (彩度)', 's', jitter_amp, rng)
    ax_bot.legend(h2, l2, loc='best', fontsize=9.5, framealpha=0.92, ncol=2)

    x_label_map = {'目数': '颗粒度梯度  ·  目数 (#)', '浓度%': '稀释梯度  ·  颜料浓度 (%)', '混合比例': '配比梯度  ·  混合比例（第一组分 : 第二组分）'}
    x_ticks = []
    for sc, xv in zip(sub_codes, x_vals):
        if x_type == '目数': x_ticks.append(f'{int(xv)}#')
        elif x_type == '浓度%': x_ticks.append(f'{xv:.1f}%')
        elif x_type == '混合比例': x_ticks.append(COMPOSITE_RATIO_LABEL.get(int(sc.split('-')[1]), sc))
        
    ax_bot.set_xticks(x_vals)
    ax_bot.set_xticklabels(x_ticks, fontsize=11)
    ax_bot.set_xlabel(x_label_map[x_type], fontsize=12, fontweight='bold', labelpad=10)

    for xv, sc in zip(x_vals, sub_codes):
        ax_bot.annotate(sc, xy=(xv, ax_bot.get_ylim()[0]), xytext=(0, -26), textcoords='offset points', ha='center', fontsize=8.5, color='#555555')

    n_pure_total = sum(len(pure_L[sc]) for sc in sub_codes); n_blend_total = sum(len(blend_L[sc]) for sc in sub_codes)
    fig.text(0.5, 0.005, f"纯色样本: {n_pure_total}    混合参与样本: {n_blend_total}\n"
                         f"纯色分布:  {'  |  '.join(f'{sc}: {len(pure_L[sc])}' for sc in sub_codes)}\n"
                         f"混合分布:  {'  |  '.join(f'{sc}: {len(blend_L[sc])}' for sc in sub_codes)}",
             ha='center', fontsize=8.5, bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow', alpha=0.85, edgecolor='gray', linewidth=0.8))

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    save_path = OUTPUT_DIR / f"{main_code}_{str(info['颜料名称']).replace('/', '_')}_趋势变化图.svg"
    fig.savefig(save_path, format='svg', bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存: {save_path.name}")

# ===================== 5. 执行 =====================
print("\n" + "=" * 60)
print("🚀 开始绘制趋势图...\n")
for c in MINERAL_CODES: plot_one(c, '目数')
for c in PLANT_CODES: plot_one(c, '浓度%')
for c in COMPOSITE_CODES: plot_one(c, '混合比例')
print(f"\n🎉 全部任务完成！输出目录: {OUTPUT_DIR}")
