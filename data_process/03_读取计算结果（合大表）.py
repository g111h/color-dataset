import os
import io
from pathlib import Path

import pandas as pd
import msoffcrypto
import openpyxl
from openpyxl.styles import PatternFill


# ============================================================
# 路径配置区域
# ============================================================

# 当前脚本位于：
# color-dataset/data_process/03_读取计算结果（合大表）.py
#
# parents[1] 指向项目根目录：
# color-dataset/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data_origin 文件夹
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"

# data 文件夹，用于保存最终总表
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 频谱计算器电子表格目录
BASE_PATH = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格"

# 三个采样间隔文件夹
folders = {
    "5nm": BASE_PATH / "5nm",
    "10nm": BASE_PATH / "10nm",
    "20nm": BASE_PATH / "20nm",
}

# CSV 主输出文件
output_csv_file = DATA_DIR / "数据集_精准集成总表.csv"

# XLSX 颜色预览输出文件
output_xlsx_preview_file = DATA_DIR / "数据集_精准集成总表_带颜色预览.xlsx"

# 是否额外生成带颜色预览的 xlsx
SAVE_XLSX_COLOR_PREVIEW = True

# ============================================================
# 提取配置区域
# ============================================================

# 需要提取 Reference Illuminant = D65 的 Working Space 对应的行索引
# Excel 行号 - 1
#
# 分别对应：
# Adobe RGB      第 27 行，索引 26
# Apple RGB      第 28 行，索引 27
# Bruce RGB      第 31 行，索引 30
# PAL/SECAM RGB  第 38 行，索引 37
# SMPTE-C RGB    第 40 行，索引 39
# sRGB           第 41 行，索引 40
target_space_indices = [26, 27, 30, 37, 39, 40]

# 支持读取的计算结果文件格式
SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}

# 同名文件优先级
# 如果同一个 label 同时存在：
# A001.csv
# A001.xls
# 则优先读取 A001.csv
EXTENSION_PRIORITY = {
    ".csv": 1,
    ".xls": 2,
    ".xlsx": 3,
}


# ============================================================
# 工具函数
# ============================================================

def get_file_extension(file_name):
    """
    获取文件扩展名，小写形式。
    """
    return Path(file_name).suffix.lower()


def is_supported_file(file_name):
    """
    判断是否为支持读取的计算结果文件。
    """
    ext = get_file_extension(file_name)
    return ext in SUPPORTED_EXTENSIONS


def select_files_prefer_csv(folder_path):
    """
    在指定文件夹内选择需要读取的文件。

    规则：
    1. 支持 .csv / .xls / .xlsx；
    2. 如果同一个 label 同时存在 csv 和 xls，则优先读取 csv；
    3. 同名判断依据是文件名去掉扩展名后的 stem。

    返回：
    [
        Path("xxx.csv"),
        Path("yyy.xls"),
        ...
    ]
    """
    selected = {}

    for file_name in os.listdir(folder_path):
        file_path = folder_path / file_name

        if not file_path.is_file():
            continue

        if not is_supported_file(file_name):
            continue

        stem = file_path.stem
        ext = file_path.suffix.lower()

        if stem not in selected:
            selected[stem] = file_path
        else:
            old_ext = selected[stem].suffix.lower()
            old_priority = EXTENSION_PRIORITY.get(old_ext, 999)
            new_priority = EXTENSION_PRIORITY.get(ext, 999)

            # 数字越小，优先级越高
            if new_priority < old_priority:
                selected[stem] = file_path

    return list(selected.values())


def read_csv_file(file_path):
    """
    读取 CSV 文件。

    注意：
    这里使用 header=None，因为原脚本是基于绝对行列索引读取的。
    CSV 必须保持和原 Excel 计算结果相同的表格结构。
    """
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]

    last_error = None

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                header=None,
                encoding=encoding
            )
        except Exception as e:
            last_error = e

    raise RuntimeError(f"CSV 读取失败：{file_path}，最后错误：{last_error}")


def read_excel_file(file_path):
    """
    读取 Excel 计算结果文件。

    原来的 .xls 文件通常带有 Office 默认加密，
    使用 VelvetSweatshop 密码进行内存解密读取。
    """
    suffix = file_path.suffix.lower()

    # .xls：按原逻辑，使用 msoffcrypto 解密后读取
    if suffix == ".xls":
        decrypted_file = io.BytesIO()

        with open(file_path, "rb") as f:
            office_file = msoffcrypto.OfficeFile(f)
            office_file.load_key(password="VelvetSweatshop")
            office_file.decrypt(decrypted_file)

        decrypted_file.seek(0)

        return pd.read_excel(
            decrypted_file,
            engine="xlrd",
            header=None
        )

    # .xlsx：如果以后有 xlsx，也兼容读取
    elif suffix == ".xlsx":
        return pd.read_excel(
            file_path,
            engine="openpyxl",
            header=None
        )

    else:
        raise ValueError(f"不支持的 Excel 文件格式：{file_path}")


def read_calculation_result_file(file_path):
    """
    根据文件格式读取计算结果文件。

    支持：
    - .csv
    - .xls
    - .xlsx
    """
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        return read_csv_file(file_path)

    elif suffix in {".xls", ".xlsx"}:
        return read_excel_file(file_path)

    else:
        raise ValueError(f"不支持的文件格式：{file_path}")


def safe_get_value(df, row_idx, col_idx):
    """
    安全获取 DataFrame 中指定行列的值。
    """
    try:
        return df.iloc[row_idx, col_idx]
    except Exception:
        return None


def build_hex_color(r_val, g_val, b_val):
    """
    根据 RGB 数值生成 #RRGGBB 格式十六进制颜色。
    """
    r_val = int(round(float(r_val)))
    g_val = int(round(float(g_val)))
    b_val = int(round(float(b_val)))

    r_val = max(0, min(255, r_val))
    g_val = max(0, min(255, g_val))
    b_val = max(0, min(255, b_val))

    hex_color = f"#{r_val:02X}{g_val:02X}{b_val:02X}"

    return r_val, g_val, b_val, hex_color


# ============================================================
# 主处理逻辑
# ============================================================

def main():
    all_data = []

    print("开始遍历、精准提取数据并计算 HEX...")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"计算结果根目录：{BASE_PATH}")
    print(f"最终数据输出目录：{DATA_DIR}")
    print("-" * 80)

    for sampling, folder_path in folders.items():

        if not folder_path.exists():
            print(f"⚠️ 找不到文件夹: {folder_path}，请检查路径。")
            continue

        print(f"\n正在处理 {sampling} 文件夹下的数据...")

        selected_files = select_files_prefer_csv(folder_path)

        print(f"{sampling} 文件夹内最终选择读取 {len(selected_files)} 个文件。")
        print("说明：如果同名 .csv 和 .xls 同时存在，已优先选择 .csv。")

        for file_path in selected_files:

            file_name = file_path.name
            label = file_path.stem

            try:
                # ==========================================
                # 读取计算结果文件
                # CSV 直接读取
                # XLS 使用原来的内存解密方式读取
                # ==========================================
                df = read_calculation_result_file(file_path)

                # ==========================================
                # 遍历所需的 6 个 D65 色彩空间并分别构建数据行
                # ==========================================
                for space_idx in target_space_indices:

                    try:
                        # R/G/B 分别在 L/M/N 列
                        # 即索引 11/12/13
                        r_raw = safe_get_value(df, space_idx, 11)
                        g_raw = safe_get_value(df, space_idx, 12)
                        b_raw = safe_get_value(df, space_idx, 13)

                        r_val, g_val, b_val, hex_color = build_hex_color(
                            r_raw,
                            g_raw,
                            b_raw
                        )

                    except Exception:
                        # 异常情况默认填黑色
                        r_val, g_val, b_val = 0, 0, 0
                        hex_color = "#000000"

                    # 构建数据行字典
                    # 注意：色彩学基础数据全部取自第 7 行，索引为 6
                    row_data = {
                        "Label": label,
                        "Sampling": sampling,
                        "Observer": "2-Degree",
                        "Illuminant": "D",

                        "X": safe_get_value(df, 6, 7),        # H 列
                        "Y": safe_get_value(df, 6, 8),        # I 列
                        "Z": safe_get_value(df, 6, 9),        # J 列
                        "x": safe_get_value(df, 6, 10),       # K 列
                        "y": safe_get_value(df, 6, 11),       # L 列

                        "L": safe_get_value(df, 6, 12),       # M 列
                        "a": safe_get_value(df, 6, 13),       # N 列
                        "b": safe_get_value(df, 6, 14),       # O 列

                        "C(ab)": safe_get_value(df, 6, 15),   # P 列
                        "H(ab)": safe_get_value(df, 6, 16),   # Q 列

                        "u": safe_get_value(df, 6, 17),       # R 列
                        "v": safe_get_value(df, 6, 18),       # S 列

                        "C(uv)": safe_get_value(df, 6, 19),   # T 列
                        "H(uv)": safe_get_value(df, 6, 20),   # U 列

                        # 动态读取色彩空间名称，F 列
                        "WorkingSpace": safe_get_value(df, space_idx, 5),

                        "ReferenceIlluminant": "D65",

                        "R(Red)": r_val,
                        "G(Green)": g_val,
                        "B(Blue)": b_val,

                        # CSV 里不能保存单元格背景色，
                        # 所以用十六进制文本保留颜色信息。
                        "十六进制": hex_color,

                        # 在 CSV 中只是文本；
                        # 在 XLSX 中会被填充背景色。
                        "颜色预览": hex_color,
                    }

                    all_data.append(row_data)

            except Exception as e:
                print(f"❌ 读取文件失败：{file_name}，错误：{e}")

    # ========================================================
    # 保存总表
    # ========================================================

    print("\n数据提取完毕，正在生成总表...")

    if not all_data:
        print("⚠️ 没有提取到任何有效数据，请检查文件。")
        return

    final_df = pd.DataFrame(all_data)

    # 1. 保存 CSV 主数据表
    final_df.to_csv(
        output_csv_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("-" * 80)
    print(f"✅ CSV 总表已保存至：\n{output_csv_file}")

    # 2. 保存带颜色预览的 XLSX
    if SAVE_XLSX_COLOR_PREVIEW:

        print("\n正在生成带颜色预览的 XLSX 文件...")

        try:
            final_df.to_excel(
                output_xlsx_preview_file,
                index=False,
                engine="openpyxl"
            )

            wb = openpyxl.load_workbook(output_xlsx_preview_file)
            ws = wb.active

            # “颜色预览”列在最后一列
            color_preview_col_index = len(final_df.columns)

            # 从第 2 行开始，跳过表头
            for i, row_data in enumerate(all_data, start=2):

                hex_str = row_data["十六进制"].replace("#", "")

                fill = PatternFill(
                    start_color=hex_str,
                    end_color=hex_str,
                    fill_type="solid"
                )

                ws.cell(
                    row=i,
                    column=color_preview_col_index
                ).fill = fill

            wb.save(output_xlsx_preview_file)

            print("-" * 80)
            print(f"✨ 带颜色可视化的 XLSX 总表已保存至：\n{output_xlsx_preview_file}")

        except Exception as e:
            print(f"⚠️ 保存颜色预览 XLSX 时出错: {e}")

    print("\n全部处理完成！")


if __name__ == "__main__":
    main()
