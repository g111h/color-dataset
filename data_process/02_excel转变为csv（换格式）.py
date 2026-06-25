import os
import csv
from pathlib import Path

import pandas as pd


# ============================================================
# 路径配置区域
# ============================================================

# 当前脚本位于：
# color-dataset/data_process/02_excel转变为csv（换格式）.py
#
# parents[1] 指向项目根目录：
# color-dataset/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data_origin 文件夹
DATA_ORIGIN_DIR = PROJECT_ROOT / "data_origin"

# 递归转换“数据集——频谱计算器电子表格”文件夹内的全部生成表格。
# 兼容 01 脚本生成的角色目录：
# 数据集——频谱计算器电子表格/训练集/5nm
# 数据集——频谱计算器电子表格/验证集/5nm
# 数据集——频谱计算器电子表格/基底/5nm
ROOT_DIR = DATA_ORIGIN_DIR / "数据集——频谱计算器电子表格"

# 这些是模板文件，不转换、不删除
SKIP_FILES = {
    "SpectralCalculator5nm.xls",
    "SpectralCalculator10nm.xls",
    "SpectralCalculator20nm.xls",
}

# 优先读取 Data 工作表
PREFERRED_SHEET_NAME = "Data"

# 自动重试轮数：
# 失败后下一轮只会重新扫描“还剩下的 Excel 文件”
MAX_ROUNDS = 5


# ============================================================
# 文件筛选函数
# ============================================================

def is_excel_file(path: Path) -> bool:
    """
    判断是否为 Excel 文件。
    """
    return path.suffix.lower() in [".xls", ".xlsx"]


def should_skip(path: Path) -> bool:
    """
    判断是否需要跳过该文件。
    """
    # 跳过 Excel 临时锁文件
    if path.name.startswith("~$"):
        return True

    # 跳过模板文件
    if path.name in SKIP_FILES:
        return True

    return False


def collect_excel_files():
    """
    每一轮都重新扫描目录。

    因为成功转换的 Excel 会被删除，
    所以下一轮自然只处理剩下的 Excel。
    """
    excel_files = []

    for current_dir, _, files in os.walk(ROOT_DIR):
        current_path = Path(current_dir)

        for file_name in files:
            p = current_path / file_name

            if not is_excel_file(p):
                continue

            if should_skip(p):
                continue

            excel_files.append(p)

    return excel_files


def clean_temp_csv_files():
    """
    清理上次中断可能遗留的临时文件。

    只删除本脚本生成的：
    .__tmp__.csv
    """
    for current_dir, _, files in os.walk(ROOT_DIR):
        current_path = Path(current_dir)

        for file_name in files:
            p = current_path / file_name

            if p.name.endswith(".__tmp__.csv"):
                try:
                    p.unlink()
                    print(f"已清理临时文件: {p}")
                except Exception:
                    pass


# ============================================================
# pandas 转换方式
# ============================================================

def choose_sheet_by_pandas(excel_path: Path):
    """
    pandas 读取时选择工作表。

    优先读取 Data 工作表；
    如果没有 Data，就读取第一个工作表。
    """
    xls = pd.ExcelFile(excel_path)
    sheet_names = xls.sheet_names

    if not sheet_names:
        raise RuntimeError("Excel 文件没有 sheet")

    if PREFERRED_SHEET_NAME in sheet_names:
        return PREFERRED_SHEET_NAME

    return sheet_names[0]


def convert_by_pandas(excel_path: Path, temp_csv_path: Path):
    """
    第一种方式：
    使用 pandas 读取 Excel 并写出 CSV。
    """
    sheet_name = choose_sheet_by_pandas(excel_path)

    df = pd.read_excel(
        excel_path,
        sheet_name=sheet_name,
        dtype=str
    )

    df.to_csv(
        temp_csv_path,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# Excel COM UsedRange 转换方式
# ============================================================

def normalize_value(value):
    """
    规范化单元格值。
    """
    if value is None:
        return ""
    return value


def values_to_rows(values, row_count, col_count):
    """
    将 Excel COM 返回的 UsedRange.Value 转换为二维列表。
    """
    if values is None:
        return []

    if row_count == 1 and col_count == 1:
        return [[normalize_value(values)]]

    if row_count == 1:
        return [[normalize_value(v) for v in values]]

    if col_count == 1:
        rows = []

        for item in values:
            if isinstance(item, tuple):
                rows.append([normalize_value(item[0])])
            else:
                rows.append([normalize_value(item)])

        return rows

    rows = []

    for row in values:
        rows.append([normalize_value(v) for v in row])

    return rows


def get_target_sheet(workbook):
    """
    优先读取 Data 工作表。

    如果没有 Data，就读取第一个工作表。
    """
    sheet_count = workbook.Worksheets.Count

    if sheet_count < 1:
        raise RuntimeError("Excel 文件没有 worksheet")

    for i in range(1, sheet_count + 1):
        sheet = workbook.Worksheets(i)

        if str(sheet.Name) == PREFERRED_SHEET_NAME:
            return sheet

    return workbook.Worksheets(1)


def convert_by_excel_usedrange(excel_app, excel_path: Path, temp_csv_path: Path):
    """
    第二种方式：
    使用 Excel COM 读取 UsedRange，然后写入 CSV。
    """
    workbook = None

    try:
        workbook = excel_app.Workbooks.Open(
            Filename=str(excel_path),
            UpdateLinks=0,
            ReadOnly=True,
            AddToMru=False,
            IgnoreReadOnlyRecommended=True
        )

        sheet = get_target_sheet(workbook)
        used_range = sheet.UsedRange

        row_count = used_range.Rows.Count
        col_count = used_range.Columns.Count
        values = used_range.Value

        rows = values_to_rows(values, row_count, col_count)

        with open(temp_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

    finally:
        if workbook is not None:
            workbook.Close(SaveChanges=False)


# ============================================================
# Excel COM SaveAs 转换方式
# ============================================================

def convert_by_excel_saveas(
    excel_app,
    excel_path: Path,
    temp_csv_path: Path,
    corrupt_load=0
):
    """
    第三种方式：
    让 Excel 自己另存为 CSV。

    corrupt_load:
    0 = 正常打开
    1 = 尝试修复打开
    2 = 尝试提取数据打开
    """
    workbook = None

    try:
        workbook = excel_app.Workbooks.Open(
            Filename=str(excel_path),
            UpdateLinks=0,
            ReadOnly=False,
            AddToMru=False,
            IgnoreReadOnlyRecommended=True,
            CorruptLoad=corrupt_load
        )

        sheet = get_target_sheet(workbook)
        sheet.Activate()

        # 62 = xlCSVUTF8，新版 Excel 支持
        # 6 = xlCSV，旧版 Excel 支持
        try:
            workbook.SaveAs(
                Filename=str(temp_csv_path),
                FileFormat=62,
                CreateBackup=False
            )
        except Exception:
            workbook.SaveAs(
                Filename=str(temp_csv_path),
                FileFormat=6,
                CreateBackup=False
            )

    finally:
        if workbook is not None:
            workbook.Close(SaveChanges=False)


# ============================================================
# 单文件转换核心逻辑
# ============================================================

def convert_one_excel(excel_path: Path, excel_app):
    """
    核心逻辑：

    成功：
        xxx.xls / xxx.xlsx
        ↓
        xxx.csv
        ↓
        删除原 Excel

    失败：
        保留原 Excel
        删除临时 CSV
    """
    final_csv_path = excel_path.with_suffix(".csv")
    temp_csv_path = excel_path.with_name(excel_path.stem + ".__tmp__.csv")

    if temp_csv_path.exists():
        try:
            temp_csv_path.unlink()
        except Exception:
            pass

    print(f"正在处理: {excel_path}")

    try:
        # 如果同名 CSV 已经存在，并且不是空文件，
        # 说明这个 Excel 已经有对应 CSV。
        #
        # 这种情况下直接删除原 Excel，
        # 避免出现 xls 和 csv 同时存在。
        if final_csv_path.exists() and final_csv_path.stat().st_size > 0:
            excel_path.unlink()
            print(f"已存在 CSV，删除原 Excel: {excel_path}")
            return True

        # 方法 1：pandas
        try:
            convert_by_pandas(excel_path, temp_csv_path)
        except Exception:
            pass

        # 方法 2：Excel COM UsedRange
        if not temp_csv_path.exists():
            try:
                convert_by_excel_usedrange(
                    excel_app,
                    excel_path,
                    temp_csv_path
                )
            except Exception:
                pass

        # 方法 3：Excel SaveAs 正常打开
        if not temp_csv_path.exists():
            try:
                convert_by_excel_saveas(
                    excel_app,
                    excel_path,
                    temp_csv_path,
                    corrupt_load=0
                )
            except Exception:
                pass

        # 方法 4：Excel SaveAs 修复打开
        if not temp_csv_path.exists():
            try:
                convert_by_excel_saveas(
                    excel_app,
                    excel_path,
                    temp_csv_path,
                    corrupt_load=1
                )
            except Exception:
                pass

        # 方法 5：Excel SaveAs 提取数据打开
        if not temp_csv_path.exists():
            try:
                convert_by_excel_saveas(
                    excel_app,
                    excel_path,
                    temp_csv_path,
                    corrupt_load=2
                )
            except Exception:
                pass

        if not temp_csv_path.exists():
            raise RuntimeError("转换失败")

        if temp_csv_path.stat().st_size == 0:
            raise RuntimeError("生成的 CSV 是空文件")

        if final_csv_path.exists():
            final_csv_path.unlink()

        temp_csv_path.rename(final_csv_path)

        excel_path.unlink()

        print(f"完成: {final_csv_path}")
        return True

    except Exception:
        if temp_csv_path.exists():
            try:
                temp_csv_path.unlink()
            except Exception:
                pass

        print(f"失败，保留原 Excel: {excel_path}")
        return False


# ============================================================
# 主函数
# ============================================================

def main():
    print("开始执行 Excel 转 CSV")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"转换目标目录：{ROOT_DIR}")

    if not ROOT_DIR.exists():
        print(f"目录不存在: {ROOT_DIR}")
        return

    clean_temp_csv_files()

    try:
        import win32com.client as win32
    except ImportError:
        print("缺少 pywin32，请先安装：")
        print("pip install pywin32")
        return

    excel_app = win32.DispatchEx("Excel.Application")
    excel_app.Visible = False
    excel_app.DisplayAlerts = False
    excel_app.EnableEvents = False

    try:
        excel_app.AutomationSecurity = 3
    except Exception:
        pass

    total_success = 0

    try:
        for round_index in range(1, MAX_ROUNDS + 1):
            excel_files = collect_excel_files()

            if not excel_files:
                print("\n没有剩余需要转换的 Excel 文件。")
                break

            print(f"\n第 {round_index} 轮开始")
            print(f"本轮需要处理的 Excel 数量: {len(excel_files)}")

            round_success = 0
            round_failed = 0

            for excel_path in excel_files:
                ok = convert_one_excel(excel_path, excel_app)

                if ok:
                    round_success += 1
                    total_success += 1
                else:
                    round_failed += 1

            print(f"\n第 {round_index} 轮结束")
            print(f"本轮成功转换并删除原 Excel 数量: {round_success}")
            print(f"本轮失败并保留原 Excel 数量: {round_failed}")

            # 如果这一轮一个文件都没有成功，
            # 说明继续重试意义不大，停止。
            if round_success == 0:
                print("\n本轮没有任何文件成功，停止继续重试。")
                break

    finally:
        excel_app.Quit()

    remaining_excel_files = collect_excel_files()

    print("\n全部处理完成")
    print(f"总成功转换并删除原 Excel 数量: {total_success}")
    print(f"剩余未转换 Excel 数量: {len(remaining_excel_files)}")

    if remaining_excel_files:
        print("\n剩余未转换 Excel 文件:")
        for p in remaining_excel_files:
            print(p)


if __name__ == "__main__":
    main()
