import os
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
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 定义双输出路径
output_xlsx_file = DATA_DIR / "数据集_精准集成总表_带颜色预览.xlsx"
output_csv_file = DATA_DIR / "数据集_精准集成总表.csv"

folders = {
    "5nm": BASE_PATH / "5nm",
    "10nm": BASE_PATH / "10nm",
    "20nm": BASE_PATH / "20nm"
}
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

# ============================================================
# 3. 核心遍历与提取 (专注读取 CSV 极速版)
# ============================================================
all_data = []
print(f"项目路径: {PROJECT_ROOT}\n开始极速读取 CSV 纯净计算结果...")

for sampling, folder_path in folders.items():
    if not folder_path.exists():
        continue
    
    print(f"正在处理 {sampling} 文件夹...")
    
    for file_path in folder_path.glob("*.csv"):
        label = file_path.stem
        
        df = None
        for enc in ['gbk', 'utf-8-sig', 'utf-8']:
            try:
                df = pd.read_csv(file_path, header=None, encoding=enc, skip_blank_lines=False)
                break
            except:
                continue
                
        if df is None or df.empty:
            print(f"⚠️ 无法读取或文件为空: {file_path.name}")
            continue

        # ！！！核心偏移量！！！
        OFF = -1 

        for space_idx in target_space_indices:
            try:
                r_val = int(round(clean_num(df.iloc[space_idx, 11 + OFF])))
                g_val = int(round(clean_num(df.iloc[space_idx, 12 + OFF])))
                b_val = int(round(clean_num(df.iloc[space_idx, 13 + OFF])))
                
                r_val = max(0, min(255, r_val))
                g_val = max(0, min(255, g_val))
                b_val = max(0, min(255, b_val))
                
                hex_color = f"#{r_val:02X}{g_val:02X}{b_val:02X}"
            except Exception as e:
                r_val, g_val, b_val = 0, 0, 0
                hex_color = "#000000"

            try:
                all_data.append({
                    'Label': label,
                    'Sampling': sampling,
                    'Observer': '2-Degree',
                    'Illuminant': 'D',
                    'X': clean_num(df.iloc[6, 7 + OFF]),
                    'Y': clean_num(df.iloc[6, 8 + OFF]),
                    'Z': clean_num(df.iloc[6, 9 + OFF]),
                    'x': clean_num(df.iloc[6, 10 + OFF]),
                    'y': clean_num(df.iloc[6, 11 + OFF]),
                    'L': clean_num(df.iloc[6, 12 + OFF]),
                    'a': clean_num(df.iloc[6, 13 + OFF]),
                    'b': clean_num(df.iloc[6, 14 + OFF]),
                    'C(ab)': clean_num(df.iloc[6, 15 + OFF]),
                    'H(ab)': clean_num(df.iloc[6, 16 + OFF]),
                    'u': clean_num(df.iloc[6, 17 + OFF]),
                    'v': clean_num(df.iloc[6, 18 + OFF]),
                    'C(uv)': clean_num(df.iloc[6, 19 + OFF]),
                    'H(uv)': clean_num(df.iloc[6, 20 + OFF]),
                    'WorkingSpace': df.iloc[space_idx, 5 + OFF],
                    'ReferenceIlluminant': 'D65',
                    'R(Red)': r_val,
                    'G(Green)': g_val,
                    'B(Blue)': b_val,
                    '十六进制': hex_color,
                    '颜色预览': ''  # 留给 Excel 涂色用
                })
            except Exception as e:
                pass 

# ============================================================
# 4. 生成报表与填色 (双文件输出)
# ============================================================
if not all_data:
    print("⚠️ 没有提取到任何有效数据，请检查文件夹中是否含有 .csv 文件。")
else:
    print(f"\n数据提取完毕，共 {len(all_data)} 行。正在生成双版本总表...")
    final_df = pd.DataFrame(all_data)
    
    try:
        # 【新增】：1. 导出纯净的 CSV 数据集
        # 顺手把不支持显示颜色背景的“颜色预览”列从 csv 中删掉，让数据更规整
        csv_df = final_df.drop(columns=['颜色预览'], errors='ignore')
        # utf-8-sig 可以保证你在 Excel 里面双击打开 csv 时，中文绝对不会乱码
        csv_df.to_csv(output_csv_file, index=False, encoding='utf-8-sig')
        print(f"✅ 纯数据 CSV 总表已生成：{output_csv_file.name}")
        
        # 2. 导出带颜色可视化效果的 XLSX 数据集
        print("正在为 XLSX 总表添加单元格颜色可视化效果 (请稍候)...")
        final_df.to_excel(output_xlsx_file, index=False, engine='openpyxl')
        
        wb = openpyxl.load_workbook(output_xlsx_file)
        ws = wb.active
        
        preview_col_idx = len(final_df.columns)
        
        for i, row_data in enumerate(all_data, start=2):
            hex_str = row_data["十六进制"].replace("#", "")
            fill = PatternFill(start_color=hex_str, end_color=hex_str, fill_type="solid")
            ws.cell(row=i, column=preview_col_idx).fill = fill
            
        wb.save(output_xlsx_file)
        print(f"✅ 带颜色的 XLSX 总表已生成：{output_xlsx_file.name}")
        
        print("-" * 50)
        print("✨ 全部处理成功！双文件输出完毕！")
        
    except PermissionError:
        print(f"\n❌ 【写入被拒绝】请检查是否在 Excel 中打开了目标表格，请将其关闭后重新运行脚本。")

