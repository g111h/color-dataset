import os
import re
import shutil
from pathlib import Path

import pandas as pd
import xlwings as xw


# ================= 配置区域 =================

# 当前脚本位于：
# color-dataset/data_process/01_国际标准计算（套模板）.py
#
# Path(__file__).resolve().parents[1] 指向：
# color-dataset/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data_origin 文件夹
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"

# 文件夹路径
TEMPLATE_DIR = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格"
RAW_DATA_DIR = DATA_ORIGIN_DIR / "数据集——光谱原始数据"

# 您的模板文件名
TEMPLATES = {
    "5nm": "SpectralCalculator5nm.xls",
    "10nm": "SpectralCalculator10nm.xls",
    "20nm": "SpectralCalculator20nm.xls",
}

# 根据您的描述，定义固定的坐标
START_ROW = 10       # 数据从第10行开始
WL_COL = "B"         # Wavelength(nm) 在 B 列
SAMPLE_COL = "C"     # Sample Spectrum 在 C 列
ILL_COL = "D"        # Custom Illuminant 在 D 列

# 原始光谱数据允许的文件格式
RAW_DATA_EXTENSIONS = (".csv", ".xls", ".xlsx")

# ============================================


def is_raw_data_file(filename):
    """
    判断是否为原始光谱数据文件。
    现在支持 csv / xls / xlsx。
    """
    filename_lower = filename.lower()
    return filename_lower.endswith(RAW_DATA_EXTENSIONS)


def read_raw_data(filepath):
    """
    读取原始数据表，返回字典：
    {
        波长: 反射率
    }
    """
    try:
        filepath = str(filepath)

        # 兼容读取 csv / xlsx / xls 等原始数据
        if filepath.lower().endswith(".csv"):
            try:
                df = pd.read_csv(filepath, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding="gbk")
        else:
            df = pd.read_excel(filepath)

    except Exception as e:
        print(f"读取文件失败 {filepath}: {e}")
        return None

    # 模糊匹配列名
    wl_col_name = next(
        (
            c for c in df.columns
            if "波长" in str(c) or "Wavelength" in str(c)
        ),
        None
    )

    val_col_name = next(
        (
            c for c in df.columns
            if "RawData" in str(c)
        ),
        None
    )

    if wl_col_name is None or val_col_name is None:
        print(f"文件列名匹配失败：{filepath}")
        print(f"当前列名：{list(df.columns)}")
        return None

    # 转换为字典，波长转为整数方便匹配
    return {
        int(row[wl_col_name]): row[val_col_name]
        for _, row in df.iterrows()
        if pd.notnull(row[wl_col_name])
    }


def get_final_tasks():
    """
    遍历批次文件夹，按照“后者覆盖前者”的原则整理任务。
    """
    tasks = {}

    batch_folders = [
        f for f in os.listdir(RAW_DATA_DIR)
        if os.path.isdir(os.path.join(RAW_DATA_DIR, f))
    ]

    # 确保 01, 02, 03 顺序
    batch_folders.sort()

    for batch in batch_folders:
        batch_path = os.path.join(RAW_DATA_DIR, batch)
        files = os.listdir(batch_path)

        # 寻找该批次的 baseline
        # 现在 baseline 支持：
        # baseline.csv / baseline.xls / baseline.xlsx
        baseline_file = next(
            (
                f for f in files
                if "baseline" in f.lower()
                and is_raw_data_file(f)
            ),
            None
        )

        if not baseline_file:
            print(f"跳过批次 {batch}: 未找到 baseline 文件")
            continue

        baseline_path = os.path.join(batch_path, baseline_file)

        # 记录样本文件
        for f in files:
            if f == baseline_file or not is_raw_data_file(f):
                continue

            # 后面的批次同名文件会覆盖前面的
            tasks[f] = {
                "sample_path": os.path.join(batch_path, f),
                "baseline_path": baseline_path,
                "batch": batch,
            }

    return tasks


def normalize_sample_label(base_name, batch):
    """
    对样本名做规范化：
    - 仅对批次 10 的中间属性编码执行转换。
    - 例如：C1-15 -> C1-1.5, C10-35 -> C10-3.5
    - 混合样本同样支持：C1-26+C2-43 -> C1-2.6+C2-4.3
    """
    if str(batch) != "10":
        return base_name

    def repl(match):
        pigment_id = match.group(1)
        code = match.group(2)
        # 15 => 1.5, 43 => 4.3
        return f"C{pigment_id}-{int(code[0])}.{code[1]}"

    # 仅替换 Cx-两位数字 的片段，避免误伤其它文本。
    return re.sub(r"C(\d+)-(\d{2})(?=($|\+))", repl, base_name)


def main():
    # 1. 扫描任务
    print("正在整理所有批次数据（执行覆盖逻辑）...")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"原始光谱数据目录：{RAW_DATA_DIR}")
    print(f"模板表格目录：{TEMPLATE_DIR}")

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

            output_dir = os.path.join(TEMPLATE_DIR, res_name)
            os.makedirs(output_dir, exist_ok=True)

            # 先打开一次模板读取固定的波长列表
            temp_wb = app.books.open(template_path)
            sheet = temp_wb.sheets[0]

            # 自动寻找 B 列最后一笔数据的位置
            last_row = sheet.range(f"{WL_COL}1000").end("up").row

            if last_row < START_ROW:
                print(f"模板 {template_name} 的 B 列似乎没有数据？")
                temp_wb.close()
                continue

            # 获取所有需要查找的波长
            target_wavelengths = sheet.range(
                f"{WL_COL}{START_ROW}:{WL_COL}{last_row}"
            ).value

            temp_wb.close()

            # 开始遍历样本
            for raw_filename, paths in tasks.items():
                base_name = os.path.splitext(raw_filename)[0]
                normalized_base_name = normalize_sample_label(
                    base_name, paths.get("batch")
                )
                out_filename = f"{normalized_base_name}.xls"

                # 读取原始光谱和 baseline
                sample_lookup = read_raw_data(paths["sample_path"])
                baseline_lookup = read_raw_data(paths["baseline_path"])

                if not sample_lookup or not baseline_lookup:
                    print(f" -> {raw_filename} 读取数据失败或为空，跳过。")
                    continue

                # 准备输出路径
                output_path = os.path.join(output_dir, out_filename)

                # ================= 新增：直接覆盖旧文件逻辑 =================
                if os.path.exists(output_path):
                    try:
                        os.remove(output_path)
                    except PermissionError:
                        print(
                            f" [警告] 无法覆盖文件 {out_filename}，"
                            f"可能该文件正在被其他程序打开，将跳过。"
                        )
                        continue
                # ============================================================

                print(f" 正在生成并写入: {out_filename}")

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
