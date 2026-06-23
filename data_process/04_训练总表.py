import io
import os
from pathlib import Path

import msoffcrypto
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

LAB_5NM_DIR = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格" / "5nm"
RAW_SPECTRUM_DIR = DATA_ORIGIN_DIR / "数据集——光谱原始数据"
OUTPUT_FILE = DATA_DIR / "Lab总表.csv"

SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}
EXTENSION_PRIORITY = {".csv": 1, ".xls": 2, ".xlsx": 3}
RAW_BATCHES = [f"{i:02d}" for i in range(1, 10)]
WAVELENGTHS = list(range(200, 801))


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


def build_raw_spectrum_index():
    label_to_path = {}
    label_to_batch = {}
    batch_baseline_paths = {}

    for batch in RAW_BATCHES:
        batch_dir = RAW_SPECTRUM_DIR / batch
        if not batch_dir.exists():
            print(f"警告: 未找到原始光谱批次文件夹: {batch_dir}")
            continue

        files = select_files_prefer_csv(batch_dir)
        for path in files:
            label = path.stem
            if label.lower() == "baseline":
                batch_baseline_paths[batch] = path
                continue

            # 按 01 -> 09 顺序扫描，同名 Label 后批次覆盖前批次。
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


def main():
    print("开始生成 Lab总表（横向光谱展开版）")
    print(f"5nm来源: {LAB_5NM_DIR}")
    print(f"1nm原始光谱来源: {RAW_SPECTRUM_DIR}")
    print(f"输出文件: {OUTPUT_FILE}")
    print("-" * 60)

    if not LAB_5NM_DIR.exists():
        raise FileNotFoundError(f"未找到5nm文件夹: {LAB_5NM_DIR}")
    if not RAW_SPECTRUM_DIR.exists():
        raise FileNotFoundError(f"未找到原始光谱文件夹: {RAW_SPECTRUM_DIR}")

    files = [path for path in select_files_prefer_csv(LAB_5NM_DIR) if path.stem.lower() != "baseline"]
    print(f"5nm读取文件数: {len(files)}")

    label_to_path, label_to_batch, batch_baseline_paths = build_raw_spectrum_index()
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
        # 第4行 -> iloc[3]；L/M/N列 -> iloc[11]/[12]/[13]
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

    columns = ["Label", "L", "a", "b", "ColorA", "ColorB"]
    for wavelength in WAVELENGTHS:
        columns.extend([f"{wavelength}nm_reflectance", f"{wavelength}nm_baseline"])

    df_out = pd.DataFrame(rows, columns=columns)

    tmp_file = OUTPUT_FILE.with_name(OUTPUT_FILE.stem + ".__tmp__.csv")
    if tmp_file.exists():
        tmp_file.unlink()

    df_out.to_csv(tmp_file, index=False, encoding="utf-8-sig")
    os.replace(tmp_file, OUTPUT_FILE)

    print("-" * 60)
    print("生成完成")
    print(f"输出: {OUTPUT_FILE}")
    print(f"行数: {len(df_out)}")
    print(f"列数: {len(df_out.columns)}")
    print("列结构: Label | L | a | b | ColorA | ColorB | 200-800nm reflectance/baseline")
    if missing_spectrum_labels:
        print(f"警告: {len(missing_spectrum_labels)} 个 Label 未匹配到原始光谱")
        print(", ".join(missing_spectrum_labels[:20]))
    print("-" * 60)


if __name__ == "__main__":
    main()
