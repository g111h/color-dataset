import os
import shutil
import pandas as pd
import xlwings as xw

# ================= 配置区域 =================
# 文件夹路径
TEMPLATE_DIR = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格"
RAW_DATA_DIR = r"E:\桌面\颜料数据集\数据集——光谱原始数据"

# 您的模板文件名
TEMPLATES = {
    "5nm": "SpectralCalculator5nm.xls",
    "10nm": "SpectralCalculator10nm.xls",
    "20nm": "SpectralCalculator20nm.xls"
}

# 根据您的描述，定义固定的坐标
START_ROW = 10         # 数据从第10行开始
WL_COL = "B"           # Wavelength(nm) 在 B 列
SAMPLE_COL = "C"       # Sample Spectrum 在 C 列
ILL_COL = "D"          # Custom Illuminant 在 D 列
# ============================================

def read_raw_data(filepath):
    """
    读取原始数据表，返回字典 {波长: 反射率}
    """
    try:
        # 兼容读取xlsx/xls/csv等原始数据
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
        print(f"读取文件失败 {filepath}: {e}")
        return None

    # 模糊匹配列名
    wl_col_name = next((c for c in df.columns if '波长' in str(c) or 'Wavelength' in str(c)), None)
    val_col_name = next((c for c in df.columns if 'RawData' in str(c)), None)

    if wl_col_name is None or val_col_name is None:
        return None

    # 转换为字典，波长转为整数方便匹配
    return {int(row[wl_col_name]): row[val_col_name] for _, row in df.iterrows() if pd.notnull(row[wl_col_name])}

def get_final_tasks():
    """
    遍历批次文件夹，按照“后者覆盖前者”的原则整理任务
    """
    tasks = {}
    batch_folders = [f for f in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, f))]
    batch_folders.sort() # 确保 01, 02, 03 顺序
    
    for batch in batch_folders:
        batch_path = os.path.join(RAW_DATA_DIR, batch)
        files = os.listdir(batch_path)
        
        # 寻找该批次的 baseline
        baseline_file = next((f for f in files if 'baseline' in f.lower() and (f.endswith('.xls') or f.endswith('.xlsx'))), None)
        if not baseline_file:
            print(f"跳过批次 {batch}: 未找到 baseline 文件")
            continue
        baseline_path = os.path.join(batch_path, baseline_file)
        
        # 记录样本文件
        for f in files:
            if f == baseline_file or not (f.endswith('.xls') or f.endswith('.xlsx')):
                continue
            # 后面的批次同名文件会覆盖前面的
            tasks[f] = {
                'sample_path': os.path.join(batch_path, f),
                'baseline_path': baseline_path
            }
    return tasks

def main():
    # 1. 扫描任务
    print("正在整理所有批次数据（执行覆盖逻辑）...")
    tasks = get_final_tasks()
    print(f"整理完成，共有 {len(tasks)} 个唯一编号的样本待处理。")

    # 2. 启动 Excel 引擎
    app = xw.App(visible=False, add_book=False)
    app.display_alerts = False
    app.screen_updating = False

    try:
        for res_name, template_name in TEMPLATES.items():
            template_path = os.path.join(TEMPLATE_DIR, template_name)
            if not os.path.exists(template_path):
                print(f"跳过：未找到模板 {template_name}")
                continue

            print(f"\n>>> 正在处理 {res_name} 文件夹...")
            os.makedirs(os.path.join(TEMPLATE_DIR, res_name), exist_ok=True)
            
            # 先打开一次模板读取固定的波长列表
            temp_wb = app.books.open(template_path)
            sheet = temp_wb.sheets[0]
            # 自动寻找B列最后一笔数据的位置
            last_row = sheet.range(f'{WL_COL}1000').end('up').row
            if last_row < START_ROW:
                print(f"模板 {template_name} 的 B 列似乎没有数据？")
                temp_wb.close()
                continue
            
            # 获取所有需要查找的波长
            target_wavelengths = sheet.range(f"{WL_COL}{START_ROW}:{WL_COL}{last_row}").value
            temp_wb.close()

            # 开始遍历样本
            for raw_filename, paths in tasks.items():
                base_name = os.path.splitext(raw_filename)[0]
                out_filename = f"{base_name}.xls"
                
                # 读取原始光谱和baseline
                sample_lookup = read_raw_data(paths['sample_path'])
                baseline_lookup = read_raw_data(paths['baseline_path'])
                
                if not sample_lookup or not baseline_lookup:
                    print(f"    -> {raw_filename} 读取数据失败或为空，跳过。")
                    continue

                # 准备输出路径
                output_path = os.path.join(TEMPLATE_DIR, res_name, out_filename)
                
                # ================= 新增：直接覆盖旧文件逻辑 =================
                if os.path.exists(output_path):
                    try:
                        os.remove(output_path)
                    except PermissionError:
                        print(f"  [警告] 无法覆盖文件 {out_filename}，可能该文件正在被其他程序打开，将跳过。")
                        continue
                # ============================================================
                
                print(f"  正在生成并写入: {out_filename}")
                shutil.copy(template_path, output_path)
                
                # 写入数据
                wb = app.books.open(output_path)
                ws = wb.sheets[0]
                
                sample_values = []
                baseline_values = []
                
                for wl in target_wavelengths:
                    if wl is None:
                        sample_values.append([None])
                        baseline_values.append([None])
                        continue
                    
                    # 匹配波长对应的值
                    wl_int = int(wl)
                    s_val = sample_lookup.get(wl_int, None)
                    b_val = baseline_lookup.get(wl_int, None)
                    
                    # ================= 新增：除以100进行单位换算 =================
                    if s_val is not None:
                        s_val = float(s_val) / 100.0
                    if b_val is not None:
                        b_val = float(b_val) / 100.0
                    # ============================================================

                    sample_values.append([s_val])
                    baseline_values.append([b_val])

                # 一次性批量填入 C 列和 D 列，保护公式
                ws.range(f"{SAMPLE_COL}{START_ROW}").value = sample_values
                ws.range(f"{ILL_COL}{START_ROW}").value = baseline_values
                
                wb.save()
                wb.close()
                
    except Exception as e:
        print(f"运行中出现错误: {e}")
    finally:
        app.quit()
        print("\n全部任务处理完毕！Excel引擎已安全退出。")

if __name__ == "__main__":
    main()
