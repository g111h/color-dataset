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

DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_ROLES = ["训练集", "基底"]

# ============================================================
# 1.5 表格读取器
# ============================================================
def read_table(file_path: Path):
    if file_path.suffix.lower() == ".csv":
        for enc in ["utf-8-sig", "gbk", "utf-8"]:
            try:
                return pd.read_csv(file_path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise RuntimeError(f"CSV读取失败: {file_path}")

    return pd.read_excel(file_path)


def load_role_dataset(role_name: str):
    file_path = DATA_ANALYSIS_DIR / f"{role_name}_集成总表.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"未找到 {role_name} 集成总表: {file_path}")

    print(f"成功读取数据文件: {file_path.name}")
    df = read_table(file_path)
    df["DatasetRole"] = role_name
    return df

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

def clean_dataset(df: pd.DataFrame):
    df = df.copy()
    df["WorkingSpace"] = df["WorkingSpace"].astype(str).str.strip()

    numeric_columns = ["L", "a", "b", "R(Red)", "G(Green)", "B(Blue)"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")

    df.dropna(
        subset=["WorkingSpace"] + [c for c in numeric_columns if c in df.columns],
        how="all",
        inplace=True,
    )
    return df


def calculate_delta_e(df: pd.DataFrame):
    df = df.copy()

    df["R_norm"] = df["R(Red)"] / 255.0
    df["G_norm"] = df["G(Green)"] / 255.0
    df["B_norm"] = df["B(Blue)"] / 255.0

    df["L_重构"] = 0.0
    df["a_重构"] = 0.0
    df["b_重构"] = 0.0
    df["ΔE*ab"] = 0.0

    workspaces = sorted(df["WorkingSpace"].dropna().unique())
    for ws_name in workspaces:
        mask = df["WorkingSpace"] == ws_name
        cs = get_colourspace(ws_name)
        RGB_norm = df.loc[mask, ["R_norm", "G_norm", "B_norm"]].values
        RGB_linear = cs.cctf_decoding(RGB_norm)
        XYZ_recon = np.dot(RGB_linear, cs.matrix_RGB_to_XYZ.T)
        Lab_recon = colour.XYZ_to_Lab(XYZ_recon, illuminant=cs.whitepoint)
        df.loc[mask, ["L_重构", "a_重构", "b_重构"]] = Lab_recon
        Lab_true = df.loc[mask, ["L", "a", "b"]].values
        delta_E = np.sqrt(np.sum((Lab_true - Lab_recon) ** 2, axis=1))
        df.loc[mask, "ΔE*ab"] = delta_E

    return df


def build_stats(df: pd.DataFrame):
    return (
        df.groupby("WorkingSpace")["ΔE*ab"]
        .agg(Mean="mean", Std="std", Median="median", Min="min", Max="max")
        .sort_values("Mean")
        .reset_index()
    )


def save_outputs(role_name: str, df: pd.DataFrame, stats: pd.DataFrame):
    detail_file = DATA_ANALYSIS_DIR / f"{role_name}_色差分析_详细数据.csv"
    stats_file = DATA_ANALYSIS_DIR / f"{role_name}_色差分析_统计摘要.csv"

    output_cols = [
        "DatasetRole", "Label", "Sampling", "WorkingSpace",
        "L", "a", "b", "R(Red)", "G(Green)", "B(Blue)",
        "L_重构", "a_重构", "b_重构", "ΔE*ab",
    ]
    df_out = df[output_cols].copy()

    numeric_cols_out = [
        "L", "a", "b", "R(Red)", "G(Green)", "B(Blue)",
        "L_重构", "a_重构", "b_重构", "ΔE*ab",
    ]
    df_out[numeric_cols_out] = df_out[numeric_cols_out].round(12)

    stats_numeric_cols = ["Mean", "Std", "Median", "Min", "Max"]
    stats[stats_numeric_cols] = stats[stats_numeric_cols].round(12)

    df_out.to_csv(detail_file, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    stats.to_csv(stats_file, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    print(f"结果已保存: {detail_file.name}")
    print(f"统计摘要: {stats_file.name}")


def analyze_role(role_name: str):
    print("\n" + "=" * 60)
    print(f"开始分析 {role_name}")

    df = load_role_dataset(role_name)
    df = clean_dataset(df)
    print(f"{role_name}: 成功读取 {len(df)} 行数据")

    df = calculate_delta_e(df)
    stats = build_stats(df)
    save_outputs(role_name, df, stats)

    print("\n各色彩空间色差统计")
    print(stats.to_string(index=False))


def main():
    print("开始执行色差分析：仅分析训练集与基底，不包含验证集。")
    for role_name in ANALYSIS_ROLES:
        analyze_role(role_name)
    print("\n全部色差分析完成。")


if __name__ == "__main__":
    main()
