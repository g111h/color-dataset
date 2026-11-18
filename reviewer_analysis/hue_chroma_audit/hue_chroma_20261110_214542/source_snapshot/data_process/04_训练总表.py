import io
import os
import re
from pathlib import Path

import msoffcrypto
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

LAB_ROOT = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格"
RAW_SPECTRUM_DIR = DATA_ORIGIN_DIR / "数据集——光谱原始数据"

SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}
EXTENSION_PRIORITY = {".csv": 1, ".xls": 2, ".xlsx": 3}
WAVELENGTHS = list(range(200, 801))
EXPECTED_TRAINING_ROWS = 944

ROLE_CONFIGS = {
    "训练集": {
        "lab_dir": LAB_ROOT / "训练集" / "5nm",
        "raw_batches": [f"{i:02d}" for i in range(1, 10)],
        "output_file": DATA_DIR / "Lab训练总表.csv",
    },
    "验证集": {
        "lab_dir": LAB_ROOT / "验证集" / "5nm",
        "raw_batches": ["10"],
        "output_file": DATA_DIR / "Lab验证总表.csv",
    },
    "基底": {
        "lab_dir": LAB_ROOT / "基底" / "5nm",
        "raw_batches": ["11"],
        "output_file": DATA_ANALYSIS_DIR / "Lab基底总表.csv",
    },
}


def read_csv_with_encoding(path, header=None):
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, header=header)
        except Exception:
            pass
    raise RuntimeError(f"CSV读取失败: {path}")


def select_files_prefer_csv(folder: Path):
    selected = {}

    for name in os.listdir(folder):
        path = folder / name
        if not path.is_file():
            continue
        if path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        stem = path.stem
        ext = path.suffix.lower()
        if stem not in selected:
            selected[stem] = path
            continue

        old_ext = selected[stem].suffix.lower()
        if EXTENSION_PRIORITY.get(ext, 999) < EXTENSION_PRIORITY.get(old_ext, 999):
            selected[stem] = path

    return sorted(selected.values(), key=lambda p: p.stem)


def read_table(path: Path, header=None):
    ext = path.suffix.lower()

    if ext == ".csv":
        return read_csv_with_encoding(path, header=header)

    if ext == ".xls":
        decrypted = io.BytesIO()
        with open(path, "rb") as f:
            office_file = msoffcrypto.OfficeFile(f)
            office_file.load_key(password="VelvetSweatshop")
            office_file.decrypt(decrypted)
        decrypted.seek(0)
        return pd.read_excel(decrypted, engine="xlrd", header=header)

    if ext == ".xlsx":
        return pd.read_excel(path, engine="openpyxl", header=header)

    raise ValueError(f"不支持的文件格式: {path}")


def normalize_sample_label(base_name: str, batch: str):
    """
    与 01 脚本保持一致：仅批次 10 的中间属性编码执行转换。
    例如 C1-15 -> C1-1.5，C1-26+C2-43 -> C1-2.6+C2-4.3。
    """
    if str(batch) != "10":
        return base_name

    def repl(match):
        pigment_id = match.group(1)
        code = match.group(2)
        return f"C{pigment_id}-{int(code[0])}.{code[1]}"

    return re.sub(r"C(\d+)-(\d{2})(?=($|\+))", repl, base_name)


def split_color_codes(label: str):
    if "+" in label:
        color_a, color_b = label.split("+", 1)
        return color_a.strip(), color_b.strip()
    return label, label


def find_column(columns, target_name: str):
    for column in columns:
        if str(column).strip() == target_name:
            return column
    raise KeyError(f"未找到列: {target_name}")


def find_raw_data_column(columns):
    for column in columns:
        if str(column).strip().startswith("RawData"):
            return column
    raise KeyError("未找到 RawData 列")


def read_spectrum_values(path: Path):
    df = read_table(path, header=0)
    wavelength_col = find_column(df.columns, "波长(nm)")
    raw_col = find_raw_data_column(df.columns)

    values = {}
    for _, row in df.iterrows():
        wavelength = pd.to_numeric(row[wavelength_col], errors="coerce")
        value = pd.to_numeric(row[raw_col], errors="coerce")
        if pd.isna(wavelength) or pd.isna(value):
            continue

        wavelength = int(round(float(wavelength)))
        if wavelength in WAVELENGTHS:
            values[wavelength] = float(value)

    return values


def build_raw_spectrum_index(raw_batches):
    label_to_path = {}
    label_to_batch = {}
    batch_baseline_paths = {}

    for batch in raw_batches:
        batch_dir = RAW_SPECTRUM_DIR / batch
        if not batch_dir.exists():
            print(f"警告: 未找到原始光谱批次文件夹: {batch_dir}")
            continue

        files = select_files_prefer_csv(batch_dir)
        for path in files:
            label = normalize_sample_label(path.stem, batch)
            if label.lower() == "baseline":
                batch_baseline_paths[batch] = path
                continue

            label_to_path[label] = path
            label_to_batch[label] = batch

    return label_to_path, label_to_batch, batch_baseline_paths


def build_spectrum_cache(label_to_path, label_to_batch, batch_baseline_paths):
    sample_cache = {}
    baseline_cache = {}

    def get_sample_values(label):
        if label not in label_to_path:
            return {}
        if label not in sample_cache:
            sample_cache[label] = read_spectrum_values(label_to_path[label])
        return sample_cache[label]

    def get_baseline_values(label):
        batch = label_to_batch.get(label)
        if batch is None:
            return {}
        if batch not in baseline_cache:
            baseline_path = batch_baseline_paths.get(batch)
            if baseline_path is None:
                print(f"警告: 批次 {batch} 未找到 baseline 文件")
                baseline_cache[batch] = {}
            else:
                baseline_cache[batch] = read_spectrum_values(baseline_path)
        return baseline_cache[batch]

    return get_sample_values, get_baseline_values


def build_output_columns():
    columns = ["Label", "L", "a", "b", "ColorA", "ColorB"]
    for wavelength in WAVELENGTHS:
        columns.extend([f"{wavelength}nm_reflectance", f"{wavelength}nm_baseline"])
    return columns


def write_role_table(role_name: str, config: dict):
    lab_dir = config["lab_dir"]
    raw_batches = config["raw_batches"]
    output_file = config["output_file"]

    print("-" * 60)
    print(f"开始生成 {role_name} Lab 总表")
    print(f"5nm来源: {lab_dir}")
    print(f"原始光谱批次: {', '.join(raw_batches)}")
    print(f"输出文件: {output_file}")

    if not lab_dir.exists():
        print(f"跳过 {role_name}: 未找到 5nm 文件夹")
        return
    if not RAW_SPECTRUM_DIR.exists():
        raise FileNotFoundError(f"未找到原始光谱文件夹: {RAW_SPECTRUM_DIR}")

    files = [
        path for path in select_files_prefer_csv(lab_dir)
        if path.stem.lower() != "baseline"
    ]
    print(f"5nm读取文件数: {len(files)}")

    label_to_path, label_to_batch, batch_baseline_paths = build_raw_spectrum_index(raw_batches)
    get_sample_values, get_baseline_values = build_spectrum_cache(
        label_to_path, label_to_batch, batch_baseline_paths
    )
    print(f"原始光谱可匹配 Label 数: {len(label_to_path)}")
    print(f"已找到 baseline 批次数: {len(batch_baseline_paths)}")

    rows = []
    missing_spectrum_labels = []
    for index, path in enumerate(files, start=1):
        label = path.stem
        df = read_table(path)

        # 第4行 L/M/N 列；pandas 使用 0-based 索引。
        l_value = float(df.iloc[3, 11])
        a_value = float(df.iloc[3, 12])
        b_value = float(df.iloc[3, 13])

        color_a, color_b = split_color_codes(label)

        row = {
            "Label": label,
            "L": l_value,
            "a": a_value,
            "b": b_value,
            "ColorA": color_a,
            "ColorB": color_b,
        }

        sample_values = get_sample_values(label)
        baseline_values = get_baseline_values(label)
        if not sample_values:
            missing_spectrum_labels.append(label)

        for wavelength in WAVELENGTHS:
            row[f"{wavelength}nm_reflectance"] = sample_values.get(wavelength)
            row[f"{wavelength}nm_baseline"] = baseline_values.get(wavelength)

        rows.append(row)

        if index % 100 == 0:
            print(f"已处理 {index}/{len(files)}")

    columns = build_output_columns()
    df_out = pd.DataFrame(rows, columns=columns)

    tmp_file = output_file.with_name(output_file.stem + ".__tmp__.csv")
    if tmp_file.exists():
        tmp_file.unlink()

    df_out.to_csv(tmp_file, index=False, encoding="utf-8-sig")
    os.replace(tmp_file, output_file)

    print("生成完成")
    print(f"输出: {output_file}")
    print(f"行数: {len(df_out)}")
    print(f"列数: {len(df_out.columns)}")
    if role_name == "训练集" and len(df_out) != EXPECTED_TRAINING_ROWS:
        raise ValueError(
            f"训练集期望 {EXPECTED_TRAINING_ROWS} 行，实际 {len(df_out)} 行"
        )
    if missing_spectrum_labels:
        print(f"警告: {len(missing_spectrum_labels)} 个 Label 未匹配到原始光谱")
        print(", ".join(missing_spectrum_labels[:20]))


def main():
    print("开始按训练集/验证集/基底生成 Lab 横向光谱总表")
    for role_name, config in ROLE_CONFIGS.items():
        write_role_table(role_name, config)
    print("-" * 60)
    print("全部角色 Lab 总表处理完毕")


if __name__ == "__main__":
    main()
