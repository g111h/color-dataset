import os
import io
import json
from pathlib import Path

import pandas as pd
import msoffcrypto


# ============================================================
# 路径配置区域
# ============================================================

# 当前脚本位于：
# color-dataset/data_process/04_训练总表.py
#
# parents[1] 指向项目根目录：
# color-dataset/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data_origin 文件夹
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"

# data 文件夹
# 用于读取 编号规则.csv
# 也用于输出 Lab总表.csv
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 频谱计算器电子表格目录
BASE_PATH = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格"

# 三个采样间距文件夹
folders = {
    "5nm": BASE_PATH / "5nm",
    "10nm": BASE_PATH / "10nm",
    "20nm": BASE_PATH / "20nm",
}

# 编号规则文件现在位于 data 文件夹
encoding_rule_csv = DATA_DIR / "编号规则.csv"
encoding_rule_xlsx = DATA_DIR / "编号规则.xlsx"

# 输出文件：由原来的 Lab总表.xlsx 改为 data/Lab总表.csv
output_file = DATA_DIR / "Lab总表.csv"


# ============================================================
# 原始逻辑配置区域
# ============================================================

# 定义不同采样间距对应的数据行数
sampling_rows = {
    "5nm": 121,   # (800-200)/5 + 1
    "10nm": 61,  # (800-200)/10 + 1
    "20nm": 31   # (800-200)/20 + 1
}

# 支持读取的数据文件格式
SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}

# 同名文件优先级
# 如果同一个数据同时存在：
# C1-1.csv
# C1-1.xls
# 则优先读取 C1-1.csv
EXTENSION_PRIORITY = {
    ".csv": 1,
    ".xls": 2,
    ".xlsx": 3,
}


# ============================================================
# 工具函数
# ============================================================

def read_csv_with_encoding(file_path, header=None):
    """
    兼容多种编码读取 CSV。
    """
    encodings = [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030"
    ]

    last_error = None

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                encoding=encoding,
                header=header
            )
        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"CSV 读取失败：{file_path}，最后错误：{last_error}"
    )


def read_encoding_rule():
    """
    读取编号规则表。

    当前优先读取：
    data/编号规则.csv

    同时兼容：
    data/编号规则.xlsx
    """
    if encoding_rule_csv.exists():
        print(f"正在读取编号规则表：{encoding_rule_csv}")
        return read_csv_with_encoding(
            encoding_rule_csv,
            header=0
        )

    if encoding_rule_xlsx.exists():
        print(f"正在读取编号规则表：{encoding_rule_xlsx}")
        return pd.read_excel(
            encoding_rule_xlsx,
            sheet_name="Sheet1"
        )

    raise FileNotFoundError(
        f"未找到编号规则文件：\n"
        f"{encoding_rule_csv}\n"
        f"{encoding_rule_xlsx}"
    )


def is_supported_file(file_path: Path):
    """
    判断是否为支持读取的数据文件。
    """
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def select_files_prefer_csv(folder_path: Path):
    """
    在指定文件夹内选择需要读取的文件。

    规则：
    1. 支持 .csv / .xls / .xlsx；
    2. 如果同名文件同时存在，优先读取 .csv；
    3. 同名判断依据是去掉扩展名后的文件名。
    """
    selected = {}

    for file_name in os.listdir(folder_path):
        file_path = folder_path / file_name

        if not file_path.is_file():
            continue

        if file_path.name.startswith("~$"):
            continue

        if not is_supported_file(file_path):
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


def read_result_file(file_path: Path):
    """
    读取频谱计算结果文件。

    原始逻辑：
    - .xls 使用 msoffcrypto 解密后读取
    - header=None，保持绝对行列索引

    新增兼容：
    - .csv 直接读取
    - .xlsx 直接读取
    """
    ext = file_path.suffix.lower()

    if ext == ".csv":
        return read_csv_with_encoding(
            file_path,
            header=None
        )

    if ext == ".xls":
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

    if ext == ".xlsx":
        return pd.read_excel(
            file_path,
            engine="openpyxl",
            header=None
        )

    raise ValueError(f"不支持的文件格式：{file_path}")


# ============================================================
# 主处理逻辑
# ============================================================

def main():
    print("开始生成 Lab 训练总表...")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"频谱计算器电子表格目录：{BASE_PATH}")
    print(f"编号规则 CSV：{encoding_rule_csv}")
    print(f"输出目录：{DATA_DIR}")
    print(f"输出文件：{output_file}")
    print("-" * 60)

    # ========================================================
    # 1. 读取编号规则表，构建颜色属性字典
    # ========================================================

    print("正在读取编号规则表...")

    encoding_df = read_encoding_rule()

    color_info_dict = {}

    for idx, row in encoding_df.iterrows():
        color_code = row["编号"]  # 如 C1-1

        # 将整行信息封装为字典
        color_attributes = {
            "编号": row["编号"],
            "颜料类别": row["颜料类别"],
            "颜料名称": row["颜料名称"],
            "目数": row["目数（#）"],
            "单价": row["单价（元/克）"],
            "胶水比例": row["胶水比例（胶：水）"],
            "调胶温度": row["调胶温度"],
            "调胶比": row["调胶比（颜料：胶）"],
            "稀释度": row["稀释度(颜料：稀释总液)"],
            "颜料配方": row["颜料配方"]
        }

        color_info_dict[color_code] = color_attributes

    print(f"已加载 {len(color_info_dict)} 个颜色编码的属性信息")

    # ========================================================
    # 2. 遍历三个采样间距的文件夹，提取数据
    # ========================================================

    all_data = []

    print("\n开始处理数据文件...")

    for sampling, folder_path in folders.items():

        if not folder_path.exists():
            print(f"⚠️ 找不到文件夹: {folder_path}")
            continue

        print(f"\n正在处理 {sampling} 文件夹...")

        file_count = 0
        num_rows = sampling_rows[sampling]

        selected_files = select_files_prefer_csv(folder_path)

        print(f"{sampling} 文件夹最终选择读取 {len(selected_files)} 个文件")
        print("说明：如果同名 .csv 和 .xls 同时存在，优先读取 .csv")

        for file_path in selected_files:
            file_name = file_path.name
            label = file_path.stem  # 如 C3-1+C7-2 或 C1-1

            try:
                # ====================================================
                # 读取 Excel / CSV 文件
                # ====================================================

                df = read_result_file(file_path)

                # ====================================================
                # 提取 Lab 值
                # 原逻辑：从第 7 行，索引为 6
                # M列 = L
                # N列 = a
                # O列 = b
                # ====================================================

                L_val = float(df.iloc[6, 12])
                a_val = float(df.iloc[6, 13])
                b_val = float(df.iloc[6, 14])

                # ====================================================
                # 提取光谱数据
                # 原逻辑：从第 10 行开始，索引为 9
                # B列 = 波长
                # C列 = 反射率
                # D列 = 标准白板基线
                # ====================================================

                spectrum_data = []

                for i in range(9, 9 + num_rows):
                    if i < len(df):
                        wavelength = df.iloc[i, 1]
                        reflectance = df.iloc[i, 2]
                        baseline = df.iloc[i, 3]

                        spectrum_data.append({
                            "wavelength": float(wavelength) if pd.notna(wavelength) else None,
                            "reflectance": float(reflectance) if pd.notna(reflectance) else None,
                            "baseline": float(baseline) if pd.notna(baseline) else None
                        })

                # 将光谱数据封装为 JSON 字符串
                spectrum_json = json.dumps(
                    spectrum_data,
                    ensure_ascii=False
                )

                # ====================================================
                # 解析 Label，确定 ColorA 和 ColorB
                # ====================================================

                if "+" in label:
                    # 混合色，如 C3-1+C7-2
                    colors = label.split("+")
                    color_a_code = colors[0].strip()
                    color_b_code = colors[1].strip()
                else:
                    # 单色，如 C1-1
                    color_a_code = label
                    color_b_code = label

                # 获取颜色属性信息
                color_a_info = color_info_dict.get(color_a_code, {})
                color_b_info = color_info_dict.get(color_b_code, {})

                # 将颜色属性封装为 JSON 字符串
                color_a_json = json.dumps(
                    color_a_info,
                    ensure_ascii=False
                )

                color_b_json = json.dumps(
                    color_b_info,
                    ensure_ascii=False
                )

                # ====================================================
                # 构建数据行
                # ====================================================

                row_data = {
                    "Label": label,
                    "Sampling": sampling,
                    "Spectrum": spectrum_json,
                    "L": L_val,
                    "a": a_val,
                    "b": b_val,
                    "ColorA": color_a_json,
                    "ColorB": color_b_json
                }

                all_data.append(row_data)

                file_count += 1

                if file_count % 100 == 0:
                    print(f"已处理 {file_count} 个文件...")

            except Exception as e:
                print(f"❌ 处理文件 {file_name} 时出错: {e}")

        print(f"✓ {sampling} 文件夹完成，处理了 {file_count} 个文件")

    # ========================================================
    # 3. 生成 DataFrame 并保存为 CSV
    # ========================================================

    print(f"\n数据提取完毕，共 {len(all_data)} 行数据")
    print("正在生成 Lab 总表 CSV...")

    if all_data:
        final_df = pd.DataFrame(all_data)

        # 按照原来的指定列顺序排列
        final_df = final_df[
            [
                "Label",
                "Sampling",
                "Spectrum",
                "L",
                "a",
                "b",
                "ColorA",
                "ColorB"
            ]
        ]

        # 原来是输出 Excel：
        # final_df.to_excel(output_file, index=False, engine="openpyxl")
        #
        # 现在改为输出 CSV 到 data 文件夹
        final_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("-" * 60)
        print("✨ Lab 总表已成功保存至：")
        print(f" {output_file}")
        print(f"总行数：{len(final_df)} 行")
        print("列结构：Label | Sampling | Spectrum | L | a | b | ColorA | ColorB")
        print("-" * 60)

    else:
        print("⚠️ 没有提取到任何有效数据，请检查文件路径和结构")


if __name__ == "__main__":
    main()
