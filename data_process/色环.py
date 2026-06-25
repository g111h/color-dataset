# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import matplotlib.colors as mcolors
import colour
import colour.plotting as cplt
from colour.models import RGB_Colourspace
from scipy.spatial import ConvexHull
from pathlib import Path

# ================= 0. 配置 Matplotlib 中文字体 =================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ================= 1. 严格路径定位框架 =================
# 脚本位于 data_process，所以上一级就是项目根目录
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# 严格指向数据读取与图片输出目录，绝不新建 output 文件夹
DATA_ANALYSIS_DIR = PROJECT_ROOT / 'data_analysis'
OUTPUT_DIR = PROJECT_ROOT / 'data_image'

# 确保目标文件夹存在（防止克隆仓库后缺少空文件夹）
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 定义输出图片绝对路径
output_file_ab    = OUTPUT_DIR / "ab分布散点图.svg"
output_file_cie   = OUTPUT_DIR / "CIE 1931色度图.svg"
output_file_wheel_measured = OUTPUT_DIR / "色轮分布图_实测版.svg"
output_file_wheel_filled   = OUTPUT_DIR / "色轮分布图_补色版.svg"

print(f"📂 项目根目录: {PROJECT_ROOT}")
print(f"📥 数据读取: {DATA_ANALYSIS_DIR}")
print(f"📤 图片输出: {OUTPUT_DIR}")

# ================= 1.5 万能 CSV 读取器 =================
def load_dataset(directory, keyword):
    for ext in ["*.csv", "*.xlsx", "*.xls"]:
        for file_path in directory.glob(ext):
            if keyword in file_path.name:
                print(f"📄 成功匹配数据文件: {file_path.name}")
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
    raise FileNotFoundError(f"❌ 致命错误：在 '{directory.name}' 未找到包含 '{keyword}' 的数据表！")

# ================= 2. 手动构建 Bruce RGB =================
def build_bruce_rgb():
    xr, yr = 0.6400, 0.3300
    xg, yg = 0.2800, 0.6500
    xb, yb = 0.1500, 0.0600
    whitepoint = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
    xw, yw = whitepoint

    Xr, Yr, Zr = xr/yr, 1.0, (1 - xr - yr)/yr
    Xg, Yg, Zg = xg/yg, 1.0, (1 - xg - yg)/yg
    Xb, Yb, Zb = xb/yb, 1.0, (1 - xb - yb)/yb
    Xw, Yw, Zw = xw/yw, 1.0, (1 - xw - yw)/yw

    M = np.array([[Xr, Xg, Xb],
                  [Yr, Yg, Yb],
                  [Zr, Zg, Zb]])
    S = np.linalg.solve(M, np.array([Xw, Yw, Zw]))

    M_RGB_to_XYZ = M * S
    M_XYZ_to_RGB = np.linalg.inv(M_RGB_to_XYZ)

    BRUCE_RGB = RGB_Colourspace(
        name='Bruce RGB',
        primaries=np.array([[xr, yr], [xg, yg], [xb, yb]]),
        whitepoint=whitepoint,
        whitepoint_name='D65',
        matrix_RGB_to_XYZ=M_RGB_to_XYZ,
        matrix_XYZ_to_RGB=M_XYZ_to_RGB,
        cctf_decoding=colour.models.eotf_sRGB,
        cctf_encoding=colour.models.eotf_inverse_sRGB,
    )
    return BRUCE_RGB

BRUCE_RGB = build_bruce_rgb()

# ================= 3. 色彩空间映射 =================
def get_colourspace(name):
    spaces = colour.RGB_COLOURSPACES
    name_lower = name.lower()
    if 'srgb' in name_lower:
        return spaces['sRGB']
    if 'adobe' in name_lower:
        return spaces['Adobe RGB (1998)']
    if 'apple' in name_lower:
        return spaces['Apple RGB']
    if 'bruce' in name_lower:
        return BRUCE_RGB
    if 'pal' in name_lower or 'secam' in name_lower:
        return spaces['Pal/Secam']
    if 'smpte' in name_lower:
        return spaces['SMPTE C']
    print(f"⚠️ 未识别的空间: '{name}'，回退到 sRGB")
    return spaces['sRGB']

# ================= 4. 读取数据 =================
print("\n" + "=" * 60)
print(" CIE 色度空间可视化系统（三图生成）")
print("=" * 60)
print("\n正在读取总表数据...")

# 接入万能读取器
df = load_dataset(DATA_ANALYSIS_DIR, "训练集_集成总表")

df['WorkingSpace'] = df['WorkingSpace'].astype(str).str.strip()
print(f"✅ 成功读取 {len(df)} 行数据")

sample_count = df['Label'].nunique()
sampling_count = df['Sampling'].nunique()
space_count = df['WorkingSpace'].nunique()
point_desc = f"{sample_count}样本 × {sampling_count}采样间距 × {space_count}色彩空间"

# ================= 5. 归一化 RGB 并逆向重构 L*a*b* =================
df['R_norm'] = df['R(Red)']   / 255.0
df['G_norm'] = df['G(Green)'] / 255.0
df['B_norm'] = df['B(Blue)']  / 255.0
df['L_重构'] = 0.0
df['a_重构'] = 0.0
df['b_重构'] = 0.0
df['x_重构'] = 0.0
df['y_重构'] = 0.0

print("\n开始逆向色彩重构...")
workspaces = sorted(df['WorkingSpace'].unique())
for ws_name in workspaces:
    mask = df['WorkingSpace'] == ws_name
    cs = get_colourspace(ws_name)
    RGB_norm   = df.loc[mask, ['R_norm', 'G_norm', 'B_norm']].values
    RGB_linear = cs.cctf_decoding(RGB_norm)
    XYZ_recon  = np.dot(RGB_linear, cs.matrix_RGB_to_XYZ.T)
    Lab_recon  = colour.XYZ_to_Lab(XYZ_recon, illuminant=cs.whitepoint)
    xy_recon   = colour.XYZ_to_xy(XYZ_recon)
    df.loc[mask, ['L_重构', 'a_重构', 'b_重构']] = Lab_recon
    df.loc[mask, ['x_重构', 'y_重构']]           = xy_recon

print(f"\n✅ 逆向重构完成，共 {len(df)} 个数据点")

# ================= 6. 提取数据 =================
a_vals   = df['a_重构'].values
b_vals   = df['b_重构'].values
x_coords = df['x_重构'].values
y_coords = df['y_重构'].values
L_vals   = df['L_重构'].values

# 提取 CIELCH 数据
C_ab = df['C(ab)'].values
H_ab = df['H(ab)'].values
H_rad = np.deg2rad(H_ab)

# 提取 RGB 颜色
rgb_colors = df[['R(Red)', 'G(Green)', 'B(Blue)']].values / 255.0
rgb_colors = np.clip(rgb_colors, 0, 1)

# ================= 7. 计算色域边界和覆盖率 =================
print("\n正在计算色域覆盖率...")

sRGB = colour.RGB_COLOURSPACES['sRGB']

# 7.1 a*b* 空间覆盖率
ab_samples = np.column_stack([a_vals, b_vals])
dataset_hull_ab = ConvexHull(ab_samples)

# sRGB 在 a*b* 空间的凸包
sRGB_corners = np.array([[1,0,0],[0,1,0],[0,0,1],
                          [1,1,0],[1,0,1],[0,1,1],[1,1,1],[0,0,0]])
sRGB_XYZ = colour.RGB_to_XYZ(
    sRGB_corners, sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_RGB_to_XYZ)
sRGB_Lab = colour.XYZ_to_Lab(sRGB_XYZ, illuminant=sRGB.whitepoint)
sRGB_hull_ab = ConvexHull(sRGB_Lab[:, 1:])

dataset_boundary_ab = ab_samples[dataset_hull_ab.vertices]
sRGB_boundary_ab    = sRGB_Lab[:, 1:][sRGB_hull_ab.vertices]
dataset_ab_path = MplPath(dataset_boundary_ab)

# 7.2 xy 色度空间覆盖率
xy_samples = np.column_stack([x_coords, y_coords])
dataset_hull_xy = ConvexHull(xy_samples)

sRGB_xy = colour.XYZ_to_xy(sRGB_XYZ)
sRGB_hull_xy = ConvexHull(sRGB_xy)

dataset_boundary_xy = xy_samples[dataset_hull_xy.vertices]
sRGB_boundary_xy    = sRGB_xy[sRGB_hull_xy.vertices]

coverage_ratio_ab = (dataset_hull_ab.volume / sRGB_hull_ab.volume) * 100
coverage_ratio_xy = (dataset_hull_xy.volume / sRGB_hull_xy.volume) * 100
print(f"✅ a*b* 空间覆盖率: {coverage_ratio_ab:.2f}%")
print(f"✅ xy  空间覆盖率: {coverage_ratio_xy:.2f}%")

# 采样索引（三张图共用）
sample_interval = 5
sampled_indices = np.arange(0, len(df), sample_interval)
rgb_sampled     = rgb_colors[sampled_indices]

# =============================================================================
# 图1: a*b* 分布散点图
# =============================================================================
print("\n正在绘制 a*b* 分布散点图...")
fig1, ax1 = plt.subplots(figsize=(12, 11), dpi=150)

sRGB_polygon_ab = Polygon(
    sRGB_boundary_ab, fill=False,
    edgecolor='gray', linewidth=1.5, linestyle='--', alpha=0.6,
    label='sRGB 标准色域', zorder=1)
ax1.add_patch(sRGB_polygon_ab)

dataset_polygon_ab = Polygon(
    dataset_boundary_ab, fill=True,
    facecolor='lightblue', alpha=0.15,
    edgecolor='steelblue', linewidth=1.2, linestyle='-',
    label='数据集色域边界', zorder=2)
ax1.add_patch(dataset_polygon_ab)

hexbin1 = ax1.hexbin(
    a_vals, b_vals, gridsize=35, cmap='YlOrRd',
    alpha=0.4, edgecolors='none', linewidths=0.2, mincnt=1, zorder=3)

a_sampled = a_vals[sampled_indices]
b_sampled = b_vals[sampled_indices]
ax1.scatter(
    a_sampled, b_sampled, c=rgb_sampled,
    s=12, alpha=0.75, edgecolors='white', linewidths=0.2, zorder=4,
    label=f'颜料样本 (采样显示 {len(sampled_indices)}/{len(df)})')

Lab_corners_sRGB = colour.XYZ_to_Lab(
    colour.RGB_to_XYZ(
        np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1]]),
        sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_RGB_to_XYZ),
    illuminant=sRGB.whitepoint)
corner_labels = ['红', '绿', '蓝', '黄', '品红', '青']
corner_colors = ['red', 'green', 'blue', 'gold', 'magenta', 'cyan']
for lab, label, color in zip(Lab_corners_sRGB, corner_labels, corner_colors):
    ax1.plot(lab[1], lab[2], 'o', color=color,
             markersize=8, markeredgecolor='white', markeredgewidth=1.5, zorder=6)
    ax1.text(lab[1], lab[2], f' {label}', fontsize=10, va='center',
             fontweight='bold', color=color, zorder=6,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                       alpha=0.7, edgecolor='none'))

cbar1 = plt.colorbar(hexbin1, ax=ax1, pad=0.02, fraction=0.046)
cbar1.set_label('样本密度', fontsize=11, fontweight='bold')
ax1.set_xlabel('a* (绿 ← → 红)', fontsize=13, fontweight='bold')
ax1.set_ylabel('b* (蓝 ← → 黄)', fontsize=13, fontweight='bold')
ax1.set_title('中国传统绢布绘画颜料数据集在 CIE L*a*b* 色度空间的覆盖分析',
              fontsize=14, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
ax1.axhline(0, color='gray', linewidth=1, alpha=0.4)
ax1.axvline(0, color='gray', linewidth=1, alpha=0.4)
ax1.set_aspect('equal')
ax1.legend(loc='upper right', fontsize=10, framealpha=0.95)

info_text1 = (
    f'色域覆盖率: {coverage_ratio_ab:.2f}% '
    f'(数据集面积: {dataset_hull_ab.volume:.0f} / '
    f'sRGB面积: {sRGB_hull_ab.volume:.0f} a*b*单位²)\n'
    f'数据点总数: {len(df):,} ({point_desc})')
fig1.text(0.5, 0.015, info_text1, ha='center', fontsize=10, fontweight='bold',
          bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow',
                    alpha=0.8, edgecolor='gray', linewidth=1))

plt.tight_layout(rect=[0, 0.04, 1, 1])
fig1.savefig(output_file_ab, format='svg', bbox_inches='tight')
print(f"✅ a*b* 分布散点图保存成功: {output_file_ab.name}")

# =============================================================================
# 图2: CIE 1931 色度图
# =============================================================================
print("\n正在绘制 CIE 1931 色度图...")
fig2, ax2 = cplt.plot_RGB_colourspaces_in_chromaticity_diagram_CIE1931(
    colourspaces=['sRGB'],
    show_whitepoints=True,
    title='',
    standalone=False,
    figsize=(12, 11))

dataset_polygon_xy = Polygon(
    dataset_boundary_xy, fill=True,
    facecolor='lightblue', alpha=0.15,
    edgecolor='steelblue', linewidth=1.2, linestyle='-',
    label='数据集色域边界', zorder=2)
ax2.add_patch(dataset_polygon_xy)

x_sampled = x_coords[sampled_indices]
y_sampled = y_coords[sampled_indices]
ax2.scatter(
    x_sampled, y_sampled, c=rgb_sampled,
    s=12, alpha=0.75, edgecolors='white', linewidths=0.2, zorder=4,
    label=f'颜料样本 (采样显示 {len(sampled_indices)}/{len(df)})')

ax2.set_title('颜料数据集在 CIE 1931 色度图的分布 (sRGB, D65, 2°)',
              fontsize=14, fontweight='bold', pad=20)
ax2.legend(loc='upper right', fontsize=10, framealpha=0.95)

info_text2 = (
    f'色域覆盖率: {coverage_ratio_xy:.2f}% '
    f'(数据集面积: {dataset_hull_xy.volume:.4f} / '
    f'sRGB面积: {sRGB_hull_xy.volume:.4f} xy单位²)\n'
    f'数据点总数: {len(df):,} ({point_desc})')
fig2.text(0.5, 0.015, info_text2, ha='center', fontsize=10, fontweight='bold',
          bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow',
                    alpha=0.8, edgecolor='gray', linewidth=1))

plt.tight_layout(rect=[0, 0.04, 1, 1])
fig2.savefig(output_file_cie, format='svg', bbox_inches='tight')
print(f"✅ CIE 1931 色度图保存成功: {output_file_cie.name}")

# =============================================================================
# 图3: 色相覆盖分析图（实测版 + 补色版）
# =============================================================================
print("\n正在绘制色相覆盖分析图...")

def draw_hue_coverage_figure(fill_within_hull: bool, output_path: Path):
    fig3 = plt.figure(figsize=(22, 7), dpi=150)
    gs = fig3.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.0], wspace=0.22)

    # --------------- 子图 3-1 ---------------
    ax3_1 = fig3.add_subplot(gs[0, 0])

    hue_bins   = np.arange(0, 361, 10)
    hue_counts, _ = np.histogram(H_ab, bins=hue_bins)

    bar_colors = []
    for i in range(len(hue_bins) - 1):
        mid_hue  = (hue_bins[i] + hue_bins[i + 1]) / 2.0
        a_rep    = 55.0 * np.cos(np.deg2rad(mid_hue))
        b_rep    = 55.0 * np.sin(np.deg2rad(mid_hue))
        lab_rep  = np.array([60.0, a_rep, b_rep])
        xyz_rep  = colour.Lab_to_XYZ(lab_rep, illuminant=sRGB.whitepoint)
        rgb_lin  = colour.XYZ_to_RGB(
            xyz_rep, sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_XYZ_to_RGB)
        rgb_enc  = np.clip(sRGB.cctf_encoding(np.clip(rgb_lin, 0, 1)), 0, 1)
        bar_colors.append(rgb_enc)

    ax3_1.bar(
        hue_bins[:-1], hue_counts, width=9,
        color=bar_colors, edgecolor='white', linewidth=1.2,
        alpha=0.92, align='edge')

    hue_regions = [
        (0,   30,  '红',   'red'),
        (30,  90,  '橙-黄', 'orange'),
        (90,  150, '黄-绿', 'yellowgreen'),
        (150, 210, '绿-青', 'mediumseagreen'),
        (210, 270, '青-蓝', 'deepskyblue'),
        (270, 330, '蓝-紫', 'mediumpurple'),
        (330, 360, '紫-红', 'hotpink'),
    ]

    y_max = hue_counts.max() * 1.15
    ax3_1.set_ylim(0, y_max)

    for h_start, h_end, label, color in hue_regions:
        ax3_1.axvspan(h_start, h_end, alpha=0.07, color=color, zorder=0)
        ax3_1.text(
            (h_start + h_end) / 2, y_max * 0.97, label,
            ha='center', va='top', fontsize=8.5, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      alpha=0.75, edgecolor=color, linewidth=1.2))

    ax3_1.set_xlabel('色相角 H°', fontsize=13, fontweight='bold')
    ax3_1.set_ylabel('样本数量', fontsize=13, fontweight='bold')
    ax3_1.set_title(
        f'颜料数据集色相分布直方图\n（{len(df):,}个数据点全色相覆盖验证）',
        fontsize=14, fontweight='bold', pad=15)
    ax3_1.set_xlim(0, 360)
    ax3_1.set_xticks(np.arange(0, 361, 30))
    ax3_1.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)

    # --------------- 子图 3-2：24面板 10×6 体素格子类孟塞尔图 ---------------
    df_tree = df[['Label', 'Sampling', 'L', 'C(ab)', 'H(ab)']].drop_duplicates(
        subset=['Label', 'Sampling']
    ).copy()
    L_tree = df_tree['L'].values
    C_tree = df_tree['C(ab)'].values
    H_tree = df_tree['H(ab)'].values

    hue_edges_24 = np.linspace(0, 360, 25)
    L_edges = np.linspace(0, 100, 11)
    c_upper = max(40, int(np.ceil(np.percentile(C_tree, 99) / 10.0) * 10))
    C_edges = np.linspace(0, c_upper, 7)
    empty_color = np.array([0.95, 0.95, 0.95])

    def build_hue_rgb_grid(h_idx):
        h_lo = hue_edges_24[h_idx]
        h_hi = hue_edges_24[h_idx + 1]
        h_center = 0.5 * (h_lo + h_hi)
        hue_mask = (H_tree >= h_lo) & (H_tree < h_hi)

        counts_grid, _, _ = np.histogram2d(
            L_tree[hue_mask], C_tree[hue_mask], bins=[L_edges, C_edges]
        )

        n_l = len(L_edges) - 1
        n_c = len(C_edges) - 1
        rgb_grid = np.tile(empty_color, (n_l, n_c, 1))
        fill_mask = np.zeros((n_l, n_c), dtype=bool)

        c_cap_idx = np.full(n_l, -1.0)
        for li in range(n_l):
            occupied_ci = np.where(counts_grid[li, :] > 0)[0]
            if occupied_ci.size > 0:
                c_cap_idx[li] = float(occupied_ci.max())

        valid_l_rows = np.where(c_cap_idx >= 0)[0]
        if fill_within_hull and valid_l_rows.size > 0:
            if valid_l_rows.size >= 2:
                c_cap_idx = np.interp(np.arange(n_l), valid_l_rows, c_cap_idx[valid_l_rows])
            else:
                c_cap_idx[:] = c_cap_idx[valid_l_rows[0]]

            kernel = np.array([1.0, 2.0, 1.0], dtype=float)
            kernel /= kernel.sum()
            c_cap_idx = np.convolve(np.pad(c_cap_idx, (1, 1), mode='edge'),
                                    kernel, mode='valid')

        l_fill_min = valid_l_rows.min() if valid_l_rows.size > 0 else n_l
        l_fill_max = valid_l_rows.max() if valid_l_rows.size > 0 else -1

        for li in range(n_l):
            for ci in range(n_c):
                l_center = 0.5 * (L_edges[li] + L_edges[li + 1])
                c_center = 0.5 * (C_edges[ci] + C_edges[ci + 1])
                a_center = c_center * np.cos(np.deg2rad(h_center))
                b_center = c_center * np.sin(np.deg2rad(h_center))
                count = counts_grid[li, ci]

                should_fill = count > 0
                if fill_within_hull and count <= 0:
                    in_hull = dataset_ab_path.contains_point((a_center, b_center))
                    in_l_span = (li >= max(0, l_fill_min - 1)) and (li <= min(n_l - 1, l_fill_max + 1))
                    in_c_cap = c_cap_idx[li] >= 0 and ci <= int(np.floor(c_cap_idx[li]))
                    should_fill = in_hull and in_l_span and in_c_cap

                if not should_fill:
                    continue

                xyz_center = colour.Lab_to_XYZ(
                    np.array([l_center, a_center, b_center]), illuminant=sRGB.whitepoint
                )
                rgb_lin_center = colour.XYZ_to_RGB(
                    xyz_center, sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_XYZ_to_RGB
                )
                rgb_base = np.clip(sRGB.cctf_encoding(np.clip(rgb_lin_center, 0, 1)), 0, 1)

                if fill_within_hull and count <= 0:
                    rgb_grid[li, ci] = 0.75 * rgb_base + 0.25 * empty_color
                else:
                    rgb_grid[li, ci] = rgb_base
                fill_mask[li, ci] = True

        return rgb_grid, fill_mask, h_lo, h_hi

    # 中间：6x4矩阵平铺的24个子图
    middle_gs = gs[0, 1].subgridspec(
        5, 6, height_ratios=[0.24, 1, 1, 1, 1], hspace=0.23, wspace=0.18
    )
    ax3_2_title = fig3.add_subplot(middle_gs[0, :])
    ax3_2_title.set_axis_off()
    panel_title = '24色相 × 10×6体素格子（类孟塞尔色彩树）- 补色版' if fill_within_hull \
        else '24色相 × 10×6体素格子（类孟塞尔色彩树）- 实测版'
    ax3_2_title.text(0.5, 0.72, panel_title, ha='center', va='center',
                     fontsize=11, fontweight='bold')
    ax3_2_title.text(0.5, 0.24, f'去重样本: {len(df_tree):,}（{sample_count}×{sampling_count}），每面板15°色相区间',
                     ha='center', va='center', fontsize=8.8)

    grids_for_3d = []
    n_l = len(L_edges) - 1
    n_c = len(C_edges) - 1

    for h_idx in range(24):
        row = 1 + h_idx // 6
        col = h_idx % 6
        panel_ax = fig3.add_subplot(middle_gs[row, col])
        rgb_grid, fill_mask, h_lo, h_hi = build_hue_rgb_grid(h_idx)
        grids_for_3d.append((rgb_grid, fill_mask, h_lo, h_hi))

        panel_ax.imshow(rgb_grid, origin='lower', interpolation='nearest', aspect='auto')
        panel_ax.set_xlim(-0.5, n_c - 0.5)
        panel_ax.set_ylim(-0.5, n_l - 0.5)
        panel_ax.set_title(f'{int(h_lo)}°-{int(h_hi)}°', fontsize=6.2, pad=1.4)

        panel_ax.set_xticks(np.arange(-0.5, n_c, 1), minor=True)
        panel_ax.set_yticks(np.arange(-0.5, n_l, 1), minor=True)
        panel_ax.grid(which='minor', color='white', linewidth=0.75)
        panel_ax.tick_params(which='minor', bottom=False, left=False)

        if col == 0:
            panel_ax.set_yticks([0, 4, 9])
            panel_ax.set_yticklabels(['L低', 'L中', 'L高'], fontsize=5.7)
        else:
            panel_ax.set_yticks([])
        if row == 4:
            panel_ax.set_xticks([0, 2.5, 5])
            panel_ax.set_xticklabels(['C低', 'C中', 'C高'], fontsize=5.7)
        else:
            panel_ax.set_xticks([])

        for spine in panel_ax.spines.values():
            spine.set_edgecolor('#8A8A8A')
            spine.set_linewidth(0.5)

    # 右侧：3D柱坐标体素树（中心灰阶轴 + 24×10×6 体素）
    ax3_3 = fig3.add_subplot(gs[0, 2], projection='3d')
    dtheta = np.deg2rad(15.0)
    dr = C_edges[1] - C_edges[0]
    dL = L_edges[1] - L_edges[0]

    # 先绘制中央灰阶轴（从黑到白）
    trunk_w = max(0.7, dr * 0.18)
    for li in range(n_l):
        l_lo = L_edges[li]
        l_center = 0.5 * (L_edges[li] + L_edges[li + 1])
        g = np.clip(l_center / 100.0, 0, 1)
        ax3_3.bar3d(
            -trunk_w / 2, -trunk_w / 2, l_lo,
            trunk_w, trunk_w, dL,
            color=(g, g, g, 0.98), edgecolor=(1, 1, 1, 0.75), linewidth=0.25, shade=False
        )

    # 再绘制颜色体素：Hue->角度, Chroma->半径, L*->高度
    for rgb_grid, fill_mask, h_lo, h_hi in grids_for_3d:
        theta = np.deg2rad(0.5 * (h_lo + h_hi))
        for li in range(n_l):
            l_lo = L_edges[li]
            for ci in range(n_c):
                if not fill_mask[li, ci]:
                    continue

                r_center = 0.5 * (C_edges[ci] + C_edges[ci + 1])
                x_center = r_center * np.cos(theta)
                y_center = r_center * np.sin(theta)

                # 近似将“径向厚度 + 切向厚度”合并为XY平面局部体素边长。
                tangential = max(0.8, r_center * dtheta)
                voxel_xy = max(0.9, min(dr * 0.95, tangential * 0.9 + dr * 0.35))

                ax3_3.bar3d(
                    x_center - voxel_xy / 2, y_center - voxel_xy / 2, l_lo,
                    voxel_xy, voxel_xy, dL,
                    color=(*rgb_grid[li, ci], 0.97),
                    edgecolor=(1, 1, 1, 0.65),
                    linewidth=0.22,
                    shade=False
                )

    ax3_3.set_title('柱坐标体素色彩树示意', fontsize=10, pad=8)
    ax3_3.view_init(elev=21, azim=-55)
    ax3_3.set_axis_off()
    lim = c_upper * 1.02
    ax3_3.set_xlim(-lim, lim)
    ax3_3.set_ylim(-lim, lim)
    ax3_3.set_zlim(0, 100)
    ax3_3.set_box_aspect((1, 1, 1.5))

    note = f'每面板固定 10×6 格；补色需同时满足a*b*凸包与L→C包络约束；纵向 L* (0~100)，横向 C(ab) (0~{c_upper})' \
        if fill_within_hull else \
        f'每面板固定 10×6 格；仅显示实测占据格；纵向 L* (0~100)，横向 C(ab) (0~{c_upper})'
    fig3.text(0.66, 0.075, note, ha='center', va='center', fontsize=8.1, color='#444444')

    density_counts, _ = np.histogram(H_ab, bins=np.arange(0, 361, 1))
    hue_int_coverage = (density_counts > 0).sum()
    info_text3 = (
        f'色相整数覆盖: {hue_int_coverage}/360度 ({hue_int_coverage/360*100:.1f}%)  |  '
        f'色相范围: {H_ab.min():.1f}° ~ {H_ab.max():.1f}°  |  '
        f'彩度范围: {C_ab.min():.1f} ~ {C_ab.max():.1f}\n'
        f'数据点总数: {len(df):,}  ({point_desc})')
    fig3.text(
        0.5, 0.018, info_text3,
        ha='center', fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow',
                  alpha=0.8, edgecolor='gray', linewidth=1))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig3.savefig(output_path, format='svg', bbox_inches='tight')
    plt.close(fig3)
    print(f"✅ 色相覆盖分析图保存成功: {output_path.name}")

draw_hue_coverage_figure(fill_within_hull=False, output_path=output_file_wheel_measured)
draw_hue_coverage_figure(fill_within_hull=True, output_path=output_file_wheel_filled)

print("\n" + "=" * 60)
print(" 🎉 全部图表生成完毕，成功存入 data_image 文件夹！")
print("=" * 60)
