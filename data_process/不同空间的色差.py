import os
import pandas as pd
import numpy as np
import colour
import csv
from colour.models import RGB_Colourspace
from pathlib import Path

# ============================================================
# 1. 自动路径寻址
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if (CURRENT_DIR.parent / "data").exists() else CURRENT_DIR

DATA_DIR = PROJECT_ROOT / 'data'
DATA_DIR.mkdir(parents=True, exist_ok=True)

output_file_detail = DATA_DIR / "色差分析_重建误差ΔEab_详细数据.csv"
output_file_stats  = DATA_DIR / "色差分析_重建误差ΔEab_统计摘要.csv"

# ============================================================
# 1.5 万能表格读取器
# ============================================================
def load_target_dataset(directory, keyword="数据集_精准集成总表"):
    for ext in ["*.csv", "*.xlsx", "*.xls"]:
        for file_path in directory.glob(ext):
            if keyword in file_path.name:
                print(f"📄 成功匹配到数据文件: {file_path.name}")
                if file_path.suffix == '.csv':
                    for enc in ['utf-8-sig', 'gbk', 'utf-8']:
                        try:
                            return pd.read_csv(file_path, encoding=enc)
                        except UnicodeDecodeError:
                            continue
                else:
                    return pd.read_excel(file_path)
    raise FileNotFoundError(f"❌ 致命错误：在 '{directory.name}' 目录下未找到包含 '{keyword}' 的数据表！")

# ============================================================
# 2. Bruce RGB 构建
# ============================================================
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
    M_primaries = np.array([[Xr, Xg, Xb], [Yr, Yg, Yb], [Zr, Zg, Zb]])
    W = np.array([Xw, Yw, Zw])
    S = np.linalg.solve(M_primaries, W)
    M_to_XYZ = M_primaries * S  
    M_to_RGB = np.linalg.inv(M_to_XYZ)
    cs = RGB_Colourspace(name='Bruce RGB', primaries=np.array([[xr, yr], [xg, yg], [xb, yb]]), whitepoint=whitepoint)
    cs.matrix_RGB_to_XYZ = M_to_XYZ
    cs.matrix_XYZ_to_RGB = M_to_RGB
    cs.cctf_decoding = lambda x: np.where(x >= 0,  x ** 2.2, -((-x) ** 2.2))
    cs.cctf_encoding = lambda x: np.where(x >= 0,  x ** (1/2.2), -((-x) ** (1/2.2)))
    return cs

BRUCE_RGB = build_bruce_rgb()

def get_colourspace(name):
    spaces = colour.RGB_COLOURSPACES
    name_lower = name.lower()
    if 'srgb' in name_lower: return spaces['sRGB']
    if 'adobe' in name_lower: return spaces['Adobe RGB (1998)']
    if 'apple' in name_lower: return spaces['Apple RGB']
    if 'bruce' in name_lower: return BRUCE_RGB
    if 'pal' in name_lower or 'secam' in name_lower: return spaces['Pal/Secam']
    if 'smpte' in name_lower: return spaces['SMPTE C']
    return spaces['sRGB']

# ============================================================
# 4. 读取与数据清洗
# ============================================================
print("\n正在读取并清洗数据...")
df = load_target_dataset(DATA_DIR, keyword="数据集_精准集成总表")

df['WorkingSpace'] = df['WorkingSpace'].astype(str).str.strip()
numeric_columns = ['L', 'a', 'b', 'R(Red)', 'G(Green)', 'B(Blue)']
for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors='coerce')

df.dropna(subset=['WorkingSpace'] + [c for c in numeric_columns if c in df.columns], how='all', inplace=True)
print(f"✅ 成功读取 {len(df)} 行数据")

# ============================================================
# 5. 计算逻辑
# ============================================================
df['R_norm'] = df['R(Red)']   / 255.0
df['G_norm'] = df['G(Green)'] / 255.0
df['B_norm'] = df['B(Blue)']  / 255.0

df['L_重构'] = 0.0
df['a_重构'] = 0.0
df['b_重构'] = 0.0
df['ΔE*ab']  = 0.0

workspaces = sorted(df['WorkingSpace'].unique())
for ws_name in workspaces:
    mask = df['WorkingSpace'] == ws_name
    cs = get_colourspace(ws_name)
    RGB_norm = df.loc[mask, ['R_norm', 'G_norm', 'B_norm']].values
    RGB_linear = cs.cctf_decoding(RGB_norm)
    XYZ_recon = np.dot(RGB_linear, cs.matrix_RGB_to_XYZ.T)
    Lab_recon = colour.XYZ_to_Lab(XYZ_recon, illuminant=cs.whitepoint)
    df.loc[mask, ['L_重构', 'a_重构', 'b_重构']] = Lab_recon
    Lab_true = df.loc[mask, ['L', 'a', 'b']].values
    delta_E = np.sqrt(np.sum((Lab_true - Lab_recon) ** 2, axis=1))
    df.loc[mask, 'ΔE*ab'] = delta_E

# ============================================================
# 6. 统计摘要表生成
# ============================================================
stats = (df.groupby('WorkingSpace')['ΔE*ab']
           .agg(Mean='mean', Std='std', Median='median', Min='min', Max='max')
           .sort_values('Mean')
           .reset_index())

# ============================================================
# 7. 【终极解决方案】：应用极限安全精度保存
# ============================================================
print("\n" + "=" * 60)
print("💾 正在保存结果到 CSV 文件...")

# 【核心动作】：保留 12 位小数（消除超长位数和科学计数法，避开 Excel 转文本机制）
output_cols = ['Label', 'Sampling', 'WorkingSpace', 'L', 'a', 'b', 'R(Red)', 'G(Green)', 'B(Blue)', 'L_重构', 'a_重构', 'b_重构', 'ΔE*ab']
df_out = df[output_cols].copy()
numeric_cols_out = ['L', 'a', 'b', 'R(Red)', 'G(Green)', 'B(Blue)', 'L_重构', 'a_重构', 'b_重构', 'ΔE*ab']

# 将详细表的数值限制在安全极限
df_out[numeric_cols_out] = df_out[numeric_cols_out].round(12)

# 将统计表的数值限制在安全极限
stats_numeric_cols = ['Mean', 'Std', 'Median', 'Min', 'Max']
stats[stats_numeric_cols] = stats[stats_numeric_cols].round(12)

# 导出（仍然禁用任何可能引起误判的双引号）
df_out.to_csv(output_file_detail, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)
stats.to_csv(output_file_stats, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)

print(f"✅ 结果已保存！已应用 12 位小数极限精度策略。")
print(f"📂 详细数据: {output_file_detail.name}")
print(f"📂 统计摘要: {output_file_stats.name}")

# ============================================================
# 8. 控制台输出
# ============================================================
print("\n" + "=" * 60)
print("📊 各色彩空间色差统计")
print("=" * 60)
print(stats.to_string(index=False))
print("\n✨ 全部任务完成！")
