import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path
import matplotlib.colors as mcolors
import colour
import colour.plotting as cplt
from colour.models import RGB_Colourspace
from scipy.spatial import ConvexHull
from pathlib import Path as FsPath

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 1. 自动路径推导
BASE_DIR = FsPath(__file__).parent.parent  # color-dataset/
DATA_ANALYSIS_DIR = BASE_DIR / 'data_analysis'
OUTPUT_DIR = BASE_DIR / 'data_image'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file_ab    = OUTPUT_DIR / 'ab分布散点图.svg'
output_file_cie   = OUTPUT_DIR / 'CIE 1931色度图.svg'
output_file_wheel = OUTPUT_DIR / '色轮分布图.svg'

# 兼容 xlsx / xls / csv
def read_table(directory: FsPath, stem_hint: str = None):
    """在 directory 中查找匹配 stem_hint 的表格文件并读取，支持 xlsx/xls/csv。"""
    for suffix in ('.xlsx', '.xls', '.csv'):
        candidates = list(directory.glob(f'*{stem_hint}*{suffix}')) if stem_hint else list(directory.glob(f'*{suffix}'))
        if candidates:
            f = candidates[0]
            print(f"✓ 找到文件: {f.name}")
            return pd.read_csv(f, encoding='utf-8-sig') if suffix == '.csv' else pd.read_excel(f)
    raise FileNotFoundError(f"在 {directory} 中未找到匹配 '{stem_hint}' 的 xlsx/xls/csv 文件")

# 2. 手动构建 Bruce RGB
def build_bruce_rgb():
    xr, yr = 0.6400, 0.3300
    xg, yg = 0.2800, 0.6500
    xb, yb = 0.1500, 0.0600
    whitepoint = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
    xw, yw = whitepoint
    Xr, Yr, Zr = xr/yr, 1.0, (1 - xr - yr)/yr
    Xg, Yg, Zg = xg/yg, 1.0, (1 - xg - yg)/yg
    Xb, Yb, Zb = xb/yb, 1.0, (1 - xb - yb)/yb
    Xw = xw / yw; Yw = 1.0; Zw = (1 - xw - yw) / yw
    M_primaries = np.array([[Xr, Xg, Xb], [Yr, Yg, Yb], [Zr, Zg, Zb]])
    S = np.linalg.solve(M_primaries, np.array([Xw, Yw, Zw]))
    M_to_XYZ = M_primaries * S
    M_to_RGB = np.linalg.inv(M_to_XYZ)
    cs = RGB_Colourspace('Bruce RGB', np.array([[xr, yr], [xg, yg], [xb, yb]]), whitepoint)
    cs.matrix_RGB_to_XYZ = M_to_XYZ
    cs.matrix_XYZ_to_RGB = M_to_RGB
    cs.cctf_decoding = lambda x: np.where(x >= 0, x ** 2.2, -((-x) ** 2.2))
    cs.cctf_encoding = lambda x: np.where(x >= 0, x ** (1/2.2), -((-x) ** (1/2.2)))
    return cs

BRUCE_RGB = build_bruce_rgb()

# 3. 色彩空间映射
def get_colourspace(name):
    spaces = colour.RGB_COLOURSPACES
    n = name.lower()
    if 'srgb'  in n: return spaces['sRGB']
    if 'adobe' in n: return spaces['Adobe RGB (1998)']
    if 'apple' in n: return spaces['Apple RGB']
    if 'bruce' in n: return BRUCE_RGB
    if 'pal'   in n or 'secam' in n: return spaces['Pal/Secam']
    if 'smpte' in n: return spaces['SMPTE C']
    print(f"⚠️ 未识别的空间: '{name}'，回退到 sRGB")
    return spaces['sRGB']

# 4. 读取数据
print("=" * 60)
print("  CIE 色度空间可视化系统（三图生成）")
print("=" * 60)
print("\n正在读取总表数据...")
df = read_table(DATA_ANALYSIS_DIR, stem_hint='训练集_集成总表')
df['WorkingSpace'] = df['WorkingSpace'].astype(str).str.strip()
print(f"✅ 成功读取 {len(df)} 行数据")

sample_count = df['Label'].nunique()
sampling_count = df['Sampling'].nunique()
space_count = df['WorkingSpace'].nunique()
point_desc = f"{sample_count}样本 × {sampling_count}采样间距 × {space_count}色彩空间"

# 5. 归一化 RGB 并逆向重构 L*a*b*
df['R_norm'] = df['R(Red)'] / 255.0
df['G_norm'] = df['G(Green)'] / 255.0
df['B_norm'] = df['B(Blue)'] / 255.0
df[['L_重构', 'a_重构', 'b_重构', 'x_重构', 'y_重构']] = 0.0

print("\n开始逆向色彩重构...")
for ws_name in sorted(df['WorkingSpace'].unique()):
    mask = df['WorkingSpace'] == ws_name
    cs = get_colourspace(ws_name)
    RGB_linear = cs.cctf_decoding(df.loc[mask, ['R_norm', 'G_norm', 'B_norm']].values)
    XYZ_recon = np.dot(RGB_linear, cs.matrix_RGB_to_XYZ.T)
    df.loc[mask, ['L_重构', 'a_重构', 'b_重构']] = colour.XYZ_to_Lab(XYZ_recon, illuminant=cs.whitepoint)
    df.loc[mask, ['x_重构', 'y_重构']] = colour.XYZ_to_xy(XYZ_recon)

print(f"\n✅ 逆向重构完成，共 {len(df)} 个数据点")

# 6. 提取数据
a_vals = df['a_重构'].values
b_vals = df['b_重构'].values
x_coords = df['x_重构'].values
y_coords = df['y_重构'].values
C_ab  = df['C(ab)'].values
H_ab  = df['H(ab)'].values
H_rad = np.deg2rad(H_ab)
rgb_colors = np.clip(df[['R(Red)', 'G(Green)', 'B(Blue)']].values / 255.0, 0, 1)

# 7. 色域边界和覆盖率
print("\n正在计算色域覆盖率...")
dataset_hull_ab = ConvexHull(np.column_stack([a_vals, b_vals]))
dataset_boundary_ab = np.column_stack([a_vals, b_vals])[dataset_hull_ab.vertices]
dataset_hull_xy = ConvexHull(np.column_stack([x_coords, y_coords]))
dataset_boundary_xy = np.column_stack([x_coords, y_coords])[dataset_hull_xy.vertices]

sRGB = colour.RGB_COLOURSPACES['sRGB']

def sample_rgb_gamut(n=40):
    t = np.linspace(0, 1, n)
    u, v = np.meshgrid(t, t)
    u, v = u.ravel(), v.ravel()
    faces = [np.c_[np.zeros_like(u), u, v], np.c_[np.ones_like(u), u, v],
             np.c_[u, np.zeros_like(u), v], np.c_[u, np.ones_like(u), v],
             np.c_[u, v, np.zeros_like(u)], np.c_[u, v, np.ones_like(u)]]
    return np.vstack(faces)

RGB_surface = sample_rgb_gamut()
XYZ_surface = colour.RGB_to_XYZ(RGB_surface, sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_RGB_to_XYZ)
Lab_surface = colour.XYZ_to_Lab(XYZ_surface, illuminant=sRGB.whitepoint)
sRGB_hull_ab = ConvexHull(Lab_surface[:, 1:])
sRGB_boundary_ab = Lab_surface[:, 1:][sRGB_hull_ab.vertices]
sRGB_hull_xy = ConvexHull(colour.XYZ_to_xy(XYZ_surface))
sRGB_boundary_xy = colour.XYZ_to_xy(XYZ_surface)[sRGB_hull_xy.vertices]

coverage_ratio_ab = (dataset_hull_ab.volume / sRGB_hull_ab.volume) * 100
coverage_ratio_xy = (dataset_hull_xy.volume / sRGB_hull_xy.volume) * 100
print(f"✅ a*b* 空间覆盖率: {coverage_ratio_ab:.2f}%")
print(f"✅ xy 空间覆盖率:   {coverage_ratio_xy:.2f}%")

sample_interval = 5
sampled_indices = np.arange(0, len(df), sample_interval)
rgb_sampled = rgb_colors[sampled_indices]

# =============================================================================
# 图1: a*b* 分布散点图
# =============================================================================
print("\n正在绘制 a*b* 分布散点图...")
fig1, ax1 = plt.subplots(figsize=(12, 11), dpi=150)
ax1.add_patch(Polygon(sRGB_boundary_ab, fill=False, edgecolor='gray', linewidth=1.5, linestyle='--', alpha=0.6, label='sRGB 标准色域', zorder=1))
ax1.add_patch(Polygon(dataset_boundary_ab, fill=True, facecolor='lightblue', alpha=0.15, edgecolor='steelblue', linewidth=1.2, linestyle='-', label='数据集色域边界', zorder=2))
hexbin1 = ax1.hexbin(a_vals, b_vals, gridsize=35, cmap='YlOrRd', alpha=0.4, edgecolors='none', linewidths=0.2, mincnt=1, zorder=3)
ax1.scatter(a_vals[sampled_indices], b_vals[sampled_indices], c=rgb_sampled, s=12, alpha=0.75, edgecolors='white', linewidths=0.2, zorder=4, label=f'颜料样本 (采样显示 {len(sampled_indices)}/{len(df)})')

Lab_corners_sRGB = colour.XYZ_to_Lab(colour.RGB_to_XYZ(np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1]]), sRGB.whitepoint, sRGB.whitepoint, sRGB.matrix_RGB_to_XYZ), illuminant=sRGB.whitepoint)
for lab, label, color in zip(Lab_corners_sRGB, ['红','绿','蓝','黄','品红','青'], ['red','green','blue','gold','magenta','cyan']):
    ax1.plot(lab[1], lab[2], 'o', color=color, markersize=8, markeredgecolor='white', markeredgewidth=1.5, zorder=6)
    ax1.text(lab[1], lab[2], f'  {label}', fontsize=10, va='center', fontweight='bold', color=color, zorder=6, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

plt.colorbar(hexbin1, ax=ax1, pad=0.02, fraction=0.046).set_label('样本密度', fontsize=11, fontweight='bold')
ax1.set_xlabel('a* (绿 ← → 红)', fontsize=13, fontweight='bold')
ax1.set_ylabel('b* (蓝 ← → 黄)', fontsize=13, fontweight='bold')
ax1.set_title('中国传统绢布绘画颜料数据集在 CIE L*a*b* 色度空间的覆盖分析', fontsize=14, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
ax1.axhline(0, color='gray', linewidth=1, alpha=0.4)
ax1.axvline(0, color='gray', linewidth=1, alpha=0.4)
ax1.set_aspect('equal')
ax1.legend(loc='upper right', fontsize=10, framealpha=0.95)
fig1.text(0.5, 0.015, f'色域覆盖率: {coverage_ratio_ab:.2f}%  (数据集面积: {dataset_hull_ab.volume:.0f} / sRGB面积: {sRGB_hull_ab.volume:.0f} a*b*单位²)\n数据点总数: {len(df):,} ({point_desc})', ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.8, edgecolor='gray', linewidth=1))
plt.tight_layout(rect=[0, 0.04, 1, 1])
fig1.savefig(output_file_ab, format='svg', bbox_inches='tight')
print(f"✅ a*b* 分布散点图保存成功: {output_file_ab}")

# =============================================================================
# 图2: CIE 1931 色度图
# =============================================================================
print("\n正在绘制 CIE 1931 色度图...")
fig2, ax2 = cplt.plot_RGB_colourspaces_in_chromaticity_diagram_CIE1931(['Adobe RGB (1998)'], show_whitepoints=True, title='', standalone=False, figsize=(12, 11))
ax2.add_patch(Polygon(dataset_boundary_xy, fill=True, facecolor='lightblue', alpha=0.15, edgecolor='steelblue', linewidth=1.2, linestyle='-', label='数据集色域边界', zorder=2))
ax2.scatter(x_coords[sampled_indices], y_coords[sampled_indices], c=rgb_sampled, s=12, alpha=0.75, edgecolors='white', linewidths=0.2, zorder=4, label=f'颜料样本 (采样显示 {len(sampled_indices)}/{len(df)})')
ax2.set_title('颜料数据集在 CIE 1931 色度图的分布 (Adobe RGB, D65, 2°)', fontsize=14, fontweight='bold', pad=20)
ax2.legend(loc='upper right', fontsize=10, framealpha=0.95)
fig2.text(0.5, 0.015, f'色域覆盖率: {coverage_ratio_xy:.2f}%  (数据集面积: {dataset_hull_xy.volume:.4f} / sRGB面积: {sRGB_hull_xy.volume:.4f} xy单位²)\n数据点总数: {len(df):,} ({point_desc})', ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.8, edgecolor='gray', linewidth=1))
plt.tight_layout(rect=[0, 0.04, 1, 1])
fig2.savefig(output_file_cie, format='svg', bbox_inches='tight')
print(f"✅ CIE 1931 色度图保存成功: {output_file_cie}")

# =============================================================================
# 图3: 色轮分布图（极坐标）
# =============================================================================
print("\n正在绘制色轮分布图...")
fig3, ax3 = plt.subplots(figsize=(11, 11), subplot_kw={'projection': 'polar'}, dpi=150)
ax3.scatter(H_rad[sampled_indices], C_ab[sampled_indices], c=rgb_colors[sampled_indices], s=80, edgecolors='white', linewidths=0.5, alpha=0.85, zorder=10)
ax3.set_title(f'颜料数据集色轮分布 (CIELCH 色彩空间)\n基于{len(df):,}个数据点（采样显示）', pad=30, fontsize=14, fontweight='bold')
ax3.set_theta_zero_location("E")
ax3.set_theta_direction(1)
ax3.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
ax3.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
ax3.set_xticklabels(['红 (0°)', '橙黄', '黄 (90°)', '黄绿', '绿 (180°)', '青蓝', '蓝 (270°)', '紫红'], fontsize=10)
ax3.set_ylabel('彩度 C*', fontsize=11, fontweight='bold')
hue_coverage = (H_ab.max() - H_ab.min()) / 360 * 100
fig3.text(0.5, 0.02, f'色相覆盖范围: {H_ab.min():.1f}° ~ {H_ab.max():.1f}° (覆盖 {hue_coverage:.1f}% 色相环)\n彩度范围: {C_ab.min():.1f} ~ {C_ab.max():.1f}  |  数据点总数: {len(df):,} (采样显示 {len(sampled_indices)})', ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.8, edgecolor='gray', linewidth=1))
plt.tight_layout(rect=[0, 0.05, 1, 1])
fig3.savefig(output_file_wheel, format='svg', bbox_inches='tight')
print(f"✅ 色轮分布图保存成功: {output_file_wheel}")

# =============================================================================
# 统计摘要
# =============================================================================
print("\n" + "=" * 60)
print("  色域覆盖分析总结")
print("=" * 60)
print(f"数据点总数:                {len(df):,}")
print(f"\na*b* 空间:")
print(f"  数据集色域面积:          {dataset_hull_ab.volume:.2f} 单位²")
print(f"  sRGB 色域面积:           {sRGB_hull_ab.volume:.2f} 单位²")
print(f"  覆盖率:                  {coverage_ratio_ab:.2f}%")
print(f"\nxy 空间 (CIE 1931):")
print(f"  数据集色域面积:          {dataset_hull_xy.volume:.6f} 单位²")
print(f"  sRGB 色域面积:           {sRGB_hull_xy.volume:.6f} 单位²")
print(f"  覆盖率:                  {coverage_ratio_xy:.2f}%")
print(f"\n色相环:")
print(f"  色相范围:                {H_ab.min():.1f}° ~ {H_ab.max():.1f}°")
print(f"  色相覆盖:                {hue_coverage:.1f}%")
print(f"  彩度范围:                {C_ab.min():.1f} ~ {C_ab.max():.1f}")
print("=" * 60)
print("✨ 所有总览图均已生成完毕！")
print("=" * 60)
