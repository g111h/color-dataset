import pandas as pd
import openpyxl
from pathlib import Path
from openpyxl.styles import PatternFill

# ============================================================
# 1. 路径自动校准
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if (CURRENT_DIR.parent / "data_origin").exists() else CURRENT_DIR

BASE_PATH = PROJECT_ROOT / "data_origin" / "数据集——频谱计算器电子表格"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

ROLE_DIRS = {
    "训练集": BASE_PATH / "训练集",
    "验证集": BASE_PATH / "验证集",
    "基底": BASE_PATH / "基底",
}

SAMPLINGS = ["5nm", "10nm", "20nm"]
target_space_indices = [26, 27, 30, 37, 39, 40]

# ============================================================
# 2. 安全数值清洗器
# ============================================================
def clean_num(val):
    """去除所有文本格式干扰，确保绝对返回干净的数字，避免 NaN 报错"""
    if pd.isna(val): 
        return 0.0
    try:
        val_str = str(val).strip().replace(',', '')
        if val_str in ('', '-'): 
            return 0.0
        return float(val_str)
    except Exception:
        return 0.0

def read_csv_result(file_path: Path):
    for enc in ["gbk", "utf-8-sig", "utf-8"]:
        try:
            return pd.read_csv(file_path, header=None, encoding=enc, skip_blank_lines=False)
        except Exception:
            continue
    return None


def collect_role_data(role_name: str, role_root: Path):
    all_data = []

    if not role_root.exists():
        print(f"跳过 {role_name}: 角色目录不存在 {role_root}")
        return all_data

    for sampling in SAMPLINGS:
        folder_path = role_root / sampling
        if not folder_path.exists():
            print(f"跳过 {role_name}/{sampling}: 文件夹不存在")
            continue

        print(f"正在处理 {role_name}/{sampling} 文件夹...")

        for file_path in sorted(folder_path.glob("*.csv")):
            if file_path.stem.lower() == "baseline":
                continue

            label = file_path.stem
            df = read_csv_result(file_path)

            if df is None or df.empty:
                print(f"无法读取或文件为空: {file_path.name}")
                continue

            # 核心偏移量：当前 CSV 与模板单元格坐标差 1。
            off = -1

            for space_idx in target_space_indices:
                try:
                    r_val = int(round(clean_num(df.iloc[space_idx, 11 + off])))
                    g_val = int(round(clean_num(df.iloc[space_idx, 12 + off])))
                    b_val = int(round(clean_num(df.iloc[space_idx, 13 + off])))

                    r_val = max(0, min(255, r_val))
                    g_val = max(0, min(255, g_val))
                    b_val = max(0, min(255, b_val))

                    hex_color = f"#{r_val:02X}{g_val:02X}{b_val:02X}"
                except Exception:
                    r_val, g_val, b_val = 0, 0, 0
                    hex_color = "#000000"

                try:
                    all_data.append({
                        "DatasetRole": role_name,
                        "Label": label,
                        "Sampling": sampling,
                        "Observer": "2-Degree",
                        "Illuminant": "D",
                        "X": clean_num(df.iloc[6, 7 + off]),
                        "Y": clean_num(df.iloc[6, 8 + off]),
                        "Z": clean_num(df.iloc[6, 9 + off]),
                        "x": clean_num(df.iloc[6, 10 + off]),
                        "y": clean_num(df.iloc[6, 11 + off]),
                        "L": clean_num(df.iloc[6, 12 + off]),
                        "a": clean_num(df.iloc[6, 13 + off]),
                        "b": clean_num(df.iloc[6, 14 + off]),
                        "C(ab)": clean_num(df.iloc[6, 15 + off]),
                        "H(ab)": clean_num(df.iloc[6, 16 + off]),
                        "u": clean_num(df.iloc[6, 17 + off]),
                        "v": clean_num(df.iloc[6, 18 + off]),
                        "C(uv)": clean_num(df.iloc[6, 19 + off]),
                        "H(uv)": clean_num(df.iloc[6, 20 + off]),
                        "WorkingSpace": df.iloc[space_idx, 5 + off],
                        "ReferenceIlluminant": "D65",
                        "R(Red)": r_val,
                        "G(Green)": g_val,
                        "B(Blue)": b_val,
                        "十六进制": hex_color,
                        "颜色预览": "",
                    })
                except Exception:
                    pass

    return all_data


def write_role_outputs(role_name: str, all_data):
    if not all_data:
        print(f"{role_name}: 没有提取到任何有效数据")
        return

    final_df = pd.DataFrame(all_data)
    csv_file = DATA_ANALYSIS_DIR / f"{role_name}_集成总表.csv"
    xlsx_file = DATA_ANALYSIS_DIR / f"{role_name}_颜色预览.xlsx"

    print(f"\n{role_name}: 数据提取完毕，共 {len(all_data)} 行。正在生成双版本总表...")

    try:
        csv_df = final_df.drop(columns=["颜色预览"], errors="ignore")
        csv_df.to_csv(csv_file, index=False, encoding="utf-8-sig")
        print(f"纯数据 CSV 总表已生成：{csv_file.name}")

        print("正在为 XLSX 总表添加单元格颜色可视化效果 (请稍候)...")
        final_df.to_excel(xlsx_file, index=False, engine="openpyxl")

        wb = openpyxl.load_workbook(xlsx_file)
        ws = wb.active

        preview_col_idx = len(final_df.columns)

        for i, row_data in enumerate(all_data, start=2):
            hex_str = row_data["十六进制"].replace("#", "")
            fill = PatternFill(start_color=hex_str, end_color=hex_str, fill_type="solid")
            ws.cell(row=i, column=preview_col_idx).fill = fill

        wb.save(xlsx_file)
        print(f"带颜色的 XLSX 总表已生成：{xlsx_file.name}")
    except PermissionError:
        print("写入被拒绝，请检查是否在 Excel 中打开了目标表格。")


def main():
    print(f"项目路径: {PROJECT_ROOT}\n开始按数据集角色读取 CSV 纯净计算结果...")

    for role_name, role_root in ROLE_DIRS.items():
        print("-" * 50)
        print(f"开始处理 {role_name}")
        role_data = collect_role_data(role_name, role_root)
        write_role_outputs(role_name, role_data)

    print("-" * 50)
    print("全部角色处理完毕")


if __name__ == "__main__":
    main()

