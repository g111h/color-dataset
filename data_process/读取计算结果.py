import os
import pandas as pd
import msoffcrypto
import io
import openpyxl
from openpyxl.styles import PatternFill

# 1. 定义文件夹路径和输出路径
base_path = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格"
folders = {
    "5nm": os.path.join(base_path, "5nm"),
    "10nm": os.path.join(base_path, "10nm"),
    "20nm": os.path.join(base_path, "20nm")
}
output_file = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格\数据集_精准集成总表_带颜色预览.xlsx"
all_data = []

print("开始遍历、精准提取数据并计算HEX（预计处理 2880 个文件，输出 17280 行）. . .")

# 需要提取 Reference Illuminant = D65 的 Working Space 对应的行索引（Excel 行号 - 1）
# 分别对应: Adobe RGB (27行), Apple RGB (28行), Bruce RGB (31行), PAL/SECAM RGB (38行), SMPTE-C RGB (40行), sRGB (41行)
target_space_indices = [26, 27, 30, 37, 39, 40]

# 2. 遍历三个维度的文件夹
for sampling, folder_path in folders.items():
    if not os.path.exists(folder_path):
        print(f"⚠️ 找不到文件夹: {folder_path}，请检查路径。")
        continue
    
    print(f"正在处理 {sampling} 文件夹下的数据. . .")
    
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.xls'):
            file_path = os.path.join(folder_path, file_name)
            label = os.path.splitext(file_name)[0]
            
            try:
                # ==========================================
                # 内存解密读取 (规避加密报错)
                # ==========================================
                decrypted_file = io.BytesIO()
                with open(file_path, "rb") as f:
                    office_file = msoffcrypto.OfficeFile(f)
                    office_file.load_key(password="VelvetSweatshop")
                    office_file.decrypt(decrypted_file)
                
                # 读取Excel，不设置表头以使用绝对数字索引
                df = pd.read_excel(decrypted_file, engine='xlrd', header=None)

                # ==========================================
                # 遍历所需的 6 个 D65 色彩空间并分别构建数据行
                # ==========================================
                for space_idx in target_space_indices:
                    try:
                        # 确保提取的值为整数型，防止浮点数报错 (Range=[0,255] 分别在 L=11, M=12, N=13列)
                        r_val = int(round(float(df.iloc[space_idx, 11])))
                        g_val = int(round(float(df.iloc[space_idx, 12])))
                        b_val = int(round(float(df.iloc[space_idx, 13])))
                        
                        # 限制范围在 0-255 内
                        r_val = max(0, min(255, r_val))
                        g_val = max(0, min(255, g_val))
                        b_val = max(0, min(255, b_val))
                        
                        # 转换为 #RRGGBB 格式
                        hex_color = f"#{r_val:02X}{g_val:02X}{b_val:02X}"
                    except Exception as e:
                        # 异常情况默认填黑色
                        r_val, g_val, b_val = 0, 0, 0
                        hex_color = "#000000"

                    # 构建数据行字典
                    # 注意：色彩学基础数据全部取自第 7 行 (索引为 6)
                    row_data = {
                        'Label': label,
                        'Sampling': sampling,
                        'Observer': '2-Degree',
                        'Illuminant': 'D',
                        'X': df.iloc[6, 7],      # H列
                        'Y': df.iloc[6, 8],      # I列
                        'Z': df.iloc[6, 9],      # J列
                        'x': df.iloc[6, 10],     # K列
                        'y': df.iloc[6, 11],     # L列
                        'L': df.iloc[6, 12],     # M列
                        'a': df.iloc[6, 13],     # N列
                        'b': df.iloc[6, 14],     # O列
                        'C(ab)': df.iloc[6, 15], # P列
                        'H(ab)': df.iloc[6, 16], # Q列
                        'u': df.iloc[6, 17],     # R列
                        'v': df.iloc[6, 18],     # S列
                        'C(uv)': df.iloc[6, 19], # T列
                        'H(uv)': df.iloc[6, 20], # U列
                        'WorkingSpace': df.iloc[space_idx, 5], # 动态读取色彩空间名称 (F列)
                        'ReferenceIlluminant': 'D65',
                        'R(Red)': r_val,
                        'G(Green)': g_val,
                        'B(Blue)': b_val,
                        '十六进制': hex_color,
                        '颜色预览': '' # 留空，由后面的代码填充背景色
                    }
                    all_data.append(row_data)

            except Exception as e:
                print(f"❌ 读取文件 {file_name} 失败: {e}")

# 3. 将所有提取好的数据转换成 DataFrame 并保存基础表
print("\n数据提取完毕，正在生成基础总表...")
if all_data:
    final_df = pd.DataFrame(all_data)
    final_df.to_excel(output_file, index=False, engine='openpyxl')
    
    # 4. 使用 openpyxl 对“颜色预览”列进行着色填充
    print("正在为总表添加单元格颜色可视化效果 (约17280行，请稍候)...")
    try:
        wb = openpyxl.load_workbook(output_file)
        ws = wb.active
        
        # 确认“颜色预览”所在列号（当前字典刚好是 25 列，因为增加了 'Illuminant': 'D'，颜色预览在第 25 列，你可以根据实际表头调整）
        # 我们用枚举的方式去染色，字典顺序固定，最后两列是“十六进制”和“颜色预览”
        color_preview_col_index = len(final_df.columns) 

        # 从第 2 行开始（跳过表头）
        for i, row_data in enumerate(all_data, start=2):
            # 获取当前行的 hex 编码并去除 "#" 以适配 openpyxl
            hex_str = row_data["十六进制"].replace("#", "")
            # 创建纯色填充对象
            fill = PatternFill(start_color=hex_str, end_color=hex_str, fill_type="solid")
            # 将填充应用到颜色预览列
            ws.cell(row=i, column=color_preview_col_index).fill = fill
            
        wb.save(output_file)
        print("-" * 50)
        print(f"✨ 处理成功！带颜色可视化的总表已保存至：\n{output_file}")
    except Exception as e:
        print(f"⚠️ 保存颜色预览时出错: {e}")
else:
    print("⚠️ 没有提取到任何有效数据，请检查文件。")
