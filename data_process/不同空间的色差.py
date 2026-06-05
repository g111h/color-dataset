import pandas as pd
import numpy as np
import colour
from colour.models import RGB_Colourspace

# 1111

# 1. 文件路径
input_file  = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格\数据集_精准集成总表_带颜色预览.xlsx"
output_file = r"E:\桌面\颜料数据集\数据集——总览\色差分析_不同色彩空间的重建误差ΔEab.xlsx"

# 2. 手动构建 Bruce RGB 色彩空间
def build_bruce_rgb():
    """
    手动构建 Bruce RGB 色彩空间对象
    原色坐标来源: Bruce Lindbloom 官网标准参数
    白点: D65, Gamma: 2.2 纯幂次
    """
    # Bruce RGB 原色色度坐标 (x, y)
    xr, yr = 0.6400, 0.3300
    xg, yg = 0.2800, 0.6500
    xb, yb = 0.1500, 0.0600

    # D65 白点 (CIE 1931 2度观察者)
    whitepoint = colour.CCS_ILLUMINANTS[
        'CIE 1931 2 Degree Standard Observer']['D65']
    xw, yw = whitepoint

    # 从色度坐标推导 XYZ (令 Y=1 归一化)
    Xr, Yr, Zr = xr/yr,          1.0, (1 - xr - yr)/yr
    Xg, Yg, Zg = xg/yg,          1.0, (1 - xg - yg)/yg
    Xb, Yb, Zb = xb/yb,          1.0, (1 - xb - yb)/yb

    # 白点的 XYZ (令 Yw=1)
    Xw = xw / yw
    Yw = 1.0
    Zw = (1 - xw - yw) / yw

    # 求各原色的亮度权重 Sr, Sg, Sb
    M_primaries = np.array([
        [Xr, Xg, Xb],
        [Yr, Yg, Yb],
        [Zr, Zg, Zb],
    ])
    W = np.array([Xw, Yw, Zw])
    S = np.linalg.solve(M_primaries, W)  # [Sr, Sg, Sb]

    # RGB -> XYZ 转换矩阵
    M_to_XYZ = M_primaries * S  # 按列广播乘以各权重
    M_to_RGB = np.linalg.inv(M_to_XYZ)

    # 组装 RGB_Colourspace 对象
    primaries_array = np.array([
        [xr, yr],
        [xg, yg],
        [xb, yb],
    ])

    cs = RGB_Colourspace(
        name      = 'Bruce RGB',
        primaries = primaries_array,
        whitepoint = whitepoint,
    )
    cs.matrix_RGB_to_XYZ = M_to_XYZ
    cs.matrix_XYZ_to_RGB = M_to_RGB

    # Gamma 2.2 纯幂次
    cs.cctf_decoding = lambda x: np.where(x >= 0,  x ** 2.2, -((-x) ** 2.2))
    cs.cctf_encoding = lambda x: np.where(x >= 0,  x ** (1/2.2), -((-x) ** (1/2.2)))

    return cs

BRUCE_RGB = build_bruce_rgb()

# 3. 色彩空间映射函数
def get_colourspace(name):
    spaces    = colour.RGB_COLOURSPACES
    name_lower = name.lower()

    if 'srgb'   in name_lower: return spaces['sRGB']
    if 'adobe'  in name_lower: return spaces['Adobe RGB (1998)']
    if 'apple'  in name_lower: return spaces['Apple RGB']
    if 'bruce'  in name_lower: return BRUCE_RGB
    if 'pal'    in name_lower or 'secam' in name_lower:
                               return spaces['Pal/Secam']
    if 'smpte'  in name_lower: return spaces['SMPTE C']

    print(f"  ⚠️  未识别的空间名称: '{name}'，已回退到 sRGB")
    return spaces['sRGB']

# 4. 读取数据
print("=" * 60)
print("🎨 不同色彩空间的屏幕显示色差评估系统")
print("=" * 60)
print("\n正在读取总表数据...")
df = pd.read_excel(input_file)
df['WorkingSpace'] = df['WorkingSpace'].astype(str).str.strip()
print(f"✅ 成功读取 {len(df)} 行数据")
print(f"📊 检测到的色彩空间: {sorted(df['WorkingSpace'].unique())}")

# 5. 归一化 RGB
df['R_norm'] = df['R(Red)']   / 255.0
df['G_norm'] = df['G(Green)'] / 255.0
df['B_norm'] = df['B(Blue)']  / 255.0

# 预分配结果列
df['L_重构']  = 0.0
df['a_重构']  = 0.0
df['b_重构']  = 0.0
df['ΔE*ab']   = 0.0

# 6. 逐空间逆向重构 Lab 并计算色差
print("\n" + "=" * 60)
print("🚀 开始逆向色彩重构运算...")
print("=" * 60)

workspaces = sorted(df['WorkingSpace'].unique())

for ws_name in workspaces:
    mask = df['WorkingSpace'] == ws_name
    cs   = get_colourspace(ws_name)

    print(f"\n处理: {ws_name}  →  内部模型: {cs.name}")

    RGB_norm = df.loc[mask, ['R_norm', 'G_norm', 'B_norm']].values

    # 步骤 1：逆 Gamma 解码 (Non-linear RGB → Linear RGB)
    RGB_linear = cs.cctf_decoding(RGB_norm)

    # 步骤 2：Linear RGB → XYZ
    XYZ_recon = np.dot(RGB_linear, cs.matrix_RGB_to_XYZ.T)

    # 步骤 3：XYZ → L*a*b*
    Lab_recon = colour.XYZ_to_Lab(XYZ_recon, illuminant=cs.whitepoint)

    df.loc[mask, ['L_重构', 'a_重构', 'b_重构']] = Lab_recon

    # 步骤 4：ΔE*ab (CIE 1976)
    Lab_true = df.loc[mask, ['L', 'a', 'b']].values
    delta_E  = np.sqrt(np.sum((Lab_true - Lab_recon) ** 2, axis=1))
    df.loc[mask, 'ΔE*ab'] = delta_E

    print(f"  样本数: {mask.sum()} | 均值: {delta_E.mean():.3f} | "
          f"中位数: {np.median(delta_E):.3f} | 最大值: {delta_E.max():.3f}")

# 7. 保存详细结果
print("\n" + "=" * 60)
print("💾 保存详细结果...")
output_cols = [
    'Label', 'Sampling', 'WorkingSpace',
    'L', 'a', 'b',
    'R(Red)', 'G(Green)', 'B(Blue)',
    'L_重构', 'a_重构', 'b_重构',
    'ΔE*ab'
]
df[output_cols].to_excel(output_file, index=False, sheet_name='详细数据', engine='openpyxl')

# 8. 生成统计摘要表并追加为第二个工作表（仅英文列名，删除样本数）
print("📊 生成统计摘要表...")
stats = (df.groupby('WorkingSpace')['ΔE*ab']
           .agg(Mean='mean', Std='std', Median='median', 
                Min='min', Max='max')
           .sort_values('Mean')
           .reset_index())

with pd.ExcelWriter(output_file, engine='openpyxl', mode='a') as writer:
    stats.to_excel(writer, sheet_name='统计摘要', index=False)

print(f"✅ 结果已保存至:\n   {output_file}")
print(f"   - 工作表1: 详细数据 ({len(df)} 行)")
print(f"   - 工作表2: 统计摘要 ({len(stats)} 行)")

# 9. 控制台输出统计摘要
print("\n" + "=" * 60)
print("📊 各色彩空间色差统计（按均值升序排列）")
print("=" * 60)
print(stats.to_string(index=False))

print("\n" + "=" * 60)
print("✨ 全部任务完成！")
print("=" * 60)
