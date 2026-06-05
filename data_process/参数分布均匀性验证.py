# -*- coding: utf-8 -*-
"""
颜料数据集 - 成分参与混合的色彩贡献趋势分析 v4
每张 SVG 内上下两个子图：上图 L*，下图 C*(ab)
双层置信区间带（95% / 68%）+ 半透明散点云 + 原色趋势线
输出 12 张 SVG
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ===================== 配置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

INPUT_TOTAL = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格\数据集_精准集成总表_带颜色预览.xlsx"
INPUT_RULES = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格\编号规则.xlsx"
OUTPUT_DIR  = r"E:\桌面\颜料数据集\数据集——总览"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MINERAL_CODES   = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']
PLANT_CODES     = ['C8', 'C9', 'C10']
COMPOSITE_CODES = ['C11', 'C12']

COMPOSITE_RATIO       = {1: 0.20, 2: 0.40, 3: 0.60, 4: 0.80}
COMPOSITE_RATIO_LABEL = {1: '1:4', 2: '2:3', 3: '3:2', 4: '4:1'}

# L* 配色（蓝系）
COLOR_L_CI95 = '#A8C8E8'
COLOR_L_CI68 = '#5A9EC8'
COLOR_L_MEAN = '#3A7FB5'
COLOR_L_PURE = '#0B2D5B'
COLOR_L_SC   = '#7BAFD4'

# C*(ab) 配色（红系）
COLOR_C_CI95 = '#F2C4A8'
COLOR_C_CI68 = '#E08055'
COLOR_C_MEAN = '#C0582A'
COLOR_C_PURE = '#7A1500'
COLOR_C_SC   = '#E8A07A'

# ===================== 1. 读取数据 =====================
print("=" * 60)
print("读取集成总表 ...")
df = pd.read_excel(INPUT_TOTAL, engine='openpyxl')
print(f"  总表行数: {len(df):,}")

print("读取编号规则表 ...")
df_rules = pd.read_excel(INPUT_RULES, engine='openpyxl')

# ===================== 2. 工艺参数映射 =====================
def col_get(row, *names, default=np.nan):
    for n in names:
        if n in row.index and pd.notna(row[n]):
            return row[n]
    return default

def parse_concentration(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        v = float(val)
        return v * 100 if v <= 1.0 else v
    s = str(val).strip().replace(' ', '')
    if s.endswith('%'):
        try:
            return float(s[:-1])
        except ValueError:
            pass
    if ':' in s:
        try:
            a, b = s.split(':')
            return float(a) / (float(a) + float(b)) * 100
        except ValueError:
            pass
    try:
        v = float(s)
        return v * 100 if v <= 1.0 else v
    except ValueError:
        return np.nan

def parse_mesh(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = re.sub(r'[^\d.]', '', str(val))
    return float(s) if s else np.nan

rules_dict = {}
for _, row in df_rules.iterrows():
    code = str(col_get(row, '编号')).strip()
    if not code or code == 'nan':
        continue
    rules_dict[code] = {
        '颜料类别': col_get(row, '颜料类别', default=''),
        '颜料名称': col_get(row, '颜料名称', default=''),
        '目数':     parse_mesh(col_get(row, '目数（#）', '目数(#)', '目数')),
        '浓度':     parse_concentration(
                        col_get(row, '稀释度(颜料：稀释总液)',
                                     '稀释度(颜料:稀释总液)',
                                     '稀释度')),
    }
print(f"  规则表编码: {len(rules_dict)} 个")

# ===================== 3. 聚合 + 反向索引 =====================
PATTERN = re.compile(r'C\d+-\d+')

def parse_components(label):
    return PATTERN.findall(str(label)) if pd.notna(label) else []

df_agg = df.groupby('Label', as_index=False).agg({
    'L': 'mean', 'a': 'mean', 'b': 'mean',
    'C(ab)': 'mean', 'H(ab)': 'mean',
})
df_agg['成分_raw'] = df_agg['Label'].apply(parse_components)
df_agg['成分']     = df_agg['成分_raw'].apply(lambda x: list(dict.fromkeys(x)))
df_agg['是纯色']   = df_agg['成分'].apply(lambda x: len(x) == 1)
print(f"  唯一 Label: {len(df_agg)}  纯色: {df_agg['是纯色'].sum()}  混合: {(~df_agg['是纯色']).sum()}")

inv_index = {code: [] for code in rules_dict}
for idx, row in df_agg.iterrows():
    for c in row['成分']:
        if c in inv_index:
            inv_index[c].append(idx)

# ===================== 4. CI 计算 =====================
def ci_stats(arr, confidence=0.95):
    a = np.asarray(arr, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    if n == 1:
        return a[0], a[0], a[0], 1
    if n == 2:
        m = a.mean()
        half = abs(a[1] - a[0]) / 2
        return m, m - half, m + half, 2
    mean = a.mean()
    se   = stats.sem(a)
    t    = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    return mean, mean - t * se, mean + t * se, n

# ===================== 5. 单轴子图绘制函数 =====================
def draw_metric_ax(ax, x_vals, sub_codes,
                   pure_vals, blend_vals,
                   ci95_lo, ci95_hi, ci68_lo, ci68_hi, mean_vals,
                   color_ci95, color_ci68, color_mean, color_pure, color_sc,
                   ylabel, marker, jitter_amp, rng):
    """
    在给定 ax 上绘制单一指标（L* 或 C*）的完整层次：
    散点云 → 95% CI → 68% CI → 均值虚线 → 原色趋势线
    返回 (handles, labels) 供外部合并图例
    """
    # 散点云
    for sc, xv in zip(sub_codes, x_vals):
        vals = blend_vals[sc]
        if vals:
            jx = xv + rng.uniform(-jitter_amp, jitter_amp, len(vals))
            ax.scatter(jx, vals,
                       color=color_sc, s=16, alpha=0.28,
                       edgecolors='none', zorder=2)

    # 95% CI 带
    fin95 = ~np.isnan(ci95_lo) & ~np.isnan(ci95_hi)
    if fin95.any():
        ax.fill_between(x_vals[fin95], ci95_lo[fin95], ci95_hi[fin95],
                        color=color_ci95, alpha=0.55, zorder=3,
                        label='95% CI 带')

    # 68% CI 带
    fin68 = ~np.isnan(ci68_lo) & ~np.isnan(ci68_hi)
    if fin68.any():
        ax.fill_between(x_vals[fin68], ci68_lo[fin68], ci68_hi[fin68],
                        color=color_ci68, alpha=0.65, zorder=4,
                        label='68% CI 带')

    # 均值虚线
    fin_m = ~np.isnan(mean_vals)
    if fin_m.any():
        ax.plot(x_vals[fin_m], mean_vals[fin_m], '--',
                color=color_mean, linewidth=2.0, alpha=0.90,
                zorder=5, label='混合参与均值')

    # 原色趋势线
    ok = ~np.isnan(pure_vals)
    if ok.any():
        ax.plot(x_vals[ok], pure_vals[ok],
                f'-{marker}',
                color=color_pure, linewidth=3.5,
                markersize=12, markerfacecolor=color_pure,
                markeredgecolor='white', markeredgewidth=2.0,
                zorder=10, label='原色自身')
        for xv, pv in zip(x_vals[ok], pure_vals[ok]):
            ax.annotate(f'{pv:.1f}', xy=(xv, pv),
                        xytext=(0, 13), textcoords='offset points',
                        ha='center', fontsize=9.5, fontweight='bold',
                        color=color_pure,
                        bbox=dict(boxstyle='round,pad=0.22',
                                  facecolor='white', alpha=0.82,
                                  edgecolor='none'))

    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold', color=color_pure)
    ax.tick_params(axis='y', colors=color_pure)
    ax.spines['left'].set_color(color_pure)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    ax.set_axisbelow(True)

    return ax.get_legend_handles_labels()

# ===================== 6. 主绘图函数 =====================
def plot_one(main_code, x_type):
    sub_codes = [f'{main_code}-{i}' for i in range(1, 5)
                 if f'{main_code}-{i}' in rules_dict]
    if not sub_codes:
        print(f"⚠️  {main_code} 规则表未找到，跳过")
        return

    # 横轴值
    def get_xv(sc):
        info = rules_dict[sc]
        if x_type == '目数':
            return info.get('目数', np.nan)
        if x_type == '浓度%':
            return info.get('浓度', np.nan)
        if x_type == '混合比例':
            return COMPOSITE_RATIO.get(int(sc.split('-')[1]), np.nan)
        return np.nan

    def get_xtick(sc, xv):
        if x_type == '目数':
            return f'{int(xv)}#' if pd.notna(xv) else sc
        if x_type == '浓度%':
            return f'{xv:.1f}%' if pd.notna(xv) else sc
        if x_type == '混合比例':
            return COMPOSITE_RATIO_LABEL.get(int(sc.split('-')[1]), sc)
        return sc

    x_vals = np.array([get_xv(sc) for sc in sub_codes], dtype=float)
    valid  = ~np.isnan(x_vals)
    if valid.sum() < 2:
        print(f"⚠️  {main_code} 横轴有效值不足，跳过")
        return

    sub_codes = [sc for sc, v in zip(sub_codes, valid) if v]
    x_vals    = x_vals[valid]
    order     = np.argsort(x_vals)
    sub_codes = [sub_codes[i] for i in order]
    x_vals    = x_vals[order]
    x_ticks   = [get_xtick(sc, xv) for sc, xv in zip(sub_codes, x_vals)]

    # 分拣
    pure_L  = {sc: [] for sc in sub_codes}
    pure_C  = {sc: [] for sc in sub_codes}
    blend_L = {sc: [] for sc in sub_codes}
    blend_C = {sc: [] for sc in sub_codes}

    for sc in sub_codes:
        for idx in inv_index.get(sc, []):
            row = df_agg.loc[idx]
            is_pure_row = row['是纯色'] and row['成分'][0] == sc
            if is_pure_row:
                pure_L[sc].append(row['L'])
                pure_C[sc].append(row['C(ab)'])
            else:
                blend_L[sc].append(row['L'])
                blend_C[sc].append(row['C(ab)'])

    # CI 构建
    def build_ci(blend_dict):
        mean_v = []
        lo95, hi95, lo68, hi68 = [], [], [], []
        for sc in sub_codes:
            mn, l95, h95, _ = ci_stats(blend_dict[sc], 0.95)
            _,  l68, h68, _ = ci_stats(blend_dict[sc], 0.68)
            mean_v.append(mn)
            lo95.append(l95); hi95.append(h95)
            lo68.append(l68); hi68.append(h68)
        return (np.array(mean_v),
                np.array(lo95), np.array(hi95),
                np.array(lo68), np.array(hi68))

    Lmean, Ll95, Lh95, Ll68, Lh68 = build_ci(blend_L)
    Cmean, Cl95, Ch95, Cl68, Ch68 = build_ci(blend_C)

    L_pure_arr = np.array([np.nanmean(pure_L[sc]) if pure_L[sc] else np.nan
                           for sc in sub_codes])
    C_pure_arr = np.array([np.nanmean(pure_C[sc]) if pure_C[sc] else np.nan
                           for sc in sub_codes])

    # ── 画布：上下两个子图，共享 x 轴 ──────────────────────────
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1,
        figsize=(12, 14),
        dpi=150,
        sharex=True,
        gridspec_kw={'hspace': 0.10, 'height_ratios': [1, 1]}
    )

    info         = rules_dict[sub_codes[0]]
    pigment_name = str(info['颜料名称'])
    category     = str(info['颜料类别'])
    span         = (x_vals.max() - x_vals.min()) if x_vals.max() > x_vals.min() else 1.0
    jitter_amp   = span * 0.018
    rng          = np.random.default_rng(42)

    # 上图：L*
    h1, l1 = draw_metric_ax(
        ax_top, x_vals, sub_codes,
        L_pure_arr, blend_L,
        Ll95, Lh95, Ll68, Lh68, Lmean,
        COLOR_L_CI95, COLOR_L_CI68, COLOR_L_MEAN, COLOR_L_PURE, COLOR_L_SC,
        ylabel='L*  (明度)', marker='o',
        jitter_amp=jitter_amp, rng=rng,
    )
    ax_top.legend(h1, l1, loc='best', fontsize=9.5,
                  framealpha=0.92, ncol=2)
    ax_top.set_title(
        f'{main_code}  {pigment_name}（{category}）'
        f'  ·  成分参与混合的色彩贡献趋势\n'
        f'实线圆点 = 原色自身  ·  CI 带 + 散点云 = 含该成分的所有混合配方',
        fontsize=13, fontweight='bold', pad=14,
    )

    # 下图：C*(ab)
    h2, l2 = draw_metric_ax(
        ax_bot, x_vals, sub_codes,
        C_pure_arr, blend_C,
        Cl95, Ch95, Cl68, Ch68, Cmean,
        COLOR_C_CI95, COLOR_C_CI68, COLOR_C_MEAN, COLOR_C_PURE, COLOR_C_SC,
        ylabel='C*(ab)  (彩度)', marker='s',
        jitter_amp=jitter_amp, rng=rng,
    )
    ax_bot.legend(h2, l2, loc='best', fontsize=9.5,
                  framealpha=0.92, ncol=2)

    # x 轴刻度（共享轴只需设一次）
    x_label_map = {
        '目数':     '颗粒度梯度  ·  目数 (#)',
        '浓度%':   '稀释梯度  ·  颜料浓度 (%)',
        '混合比例': '配比梯度  ·  混合比例（第一组分 : 第二组分）',
    }
    ax_bot.set_xticks(x_vals)
    ax_bot.set_xticklabels(x_ticks, fontsize=11)
    ax_bot.set_xlabel(x_label_map[x_type], fontsize=12,
                      fontweight='bold', labelpad=10)

    # 子编号标注在下图 x 轴刻度正下方
    for xv, sc in zip(x_vals, sub_codes):
        ax_bot.annotate(sc, xy=(xv, ax_bot.get_ylim()[0]),
                        xytext=(0, -26), textcoords='offset points',
                        ha='center', fontsize=8.5, color='#555555')

    # 底部统计注释
    n_pure_total  = sum(len(pure_L[sc])  for sc in sub_codes)
    n_blend_total = sum(len(blend_L[sc]) for sc in sub_codes)
    per_pure  = '  |  '.join(f'{sc}: {len(pure_L[sc])}'  for sc in sub_codes)
    per_blend = '  |  '.join(f'{sc}: {len(blend_L[sc])}' for sc in sub_codes)
    fig.text(
        0.5, 0.005,
        f'纯色样本: {n_pure_total}    混合参与样本: {n_blend_total}\n'
        f'纯色分布:  {per_pure}\n混合分布:  {per_blend}',
        ha='center', fontsize=8.5,
        bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                  alpha=0.85, edgecolor='gray', linewidth=0.8),
    )

    plt.tight_layout(rect=[0, 0.07, 1, 1])

    safe = pigment_name.replace('/', '_').replace('\\', '_')
    out  = os.path.join(OUTPUT_DIR, f'{main_code}_{safe}_趋势变化图.svg')
    fig.savefig(out, format='svg', bbox_inches='tight')
    plt.close(fig)
    print(f"✅  {out}   (纯色 {n_pure_total} | 混合 {n_blend_total})")

# ===================== 7. 批量执行 =====================
print("\n" + "=" * 60)
print("开始绘制 12 张趋势图（每张含 L* / C* 上下两图）...\n")

for code in MINERAL_CODES:
    plot_one(code, '目数')
for code in PLANT_CODES:
    plot_one(code, '浓度%')
for code in COMPOSITE_CODES:
    plot_one(code, '混合比例')

print("\n" + "=" * 60)
print(f"🎉  完成！输出目录: {OUTPUT_DIR}")
