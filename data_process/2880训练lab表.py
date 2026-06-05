import os
import pandas as pd
import msoffcrypto
import io
import json

# 1. 定义路径
base_path = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格"
folders = {
    "5nm": os.path.join(base_path, "5nm"),
    "10nm": os.path.join(base_path, "10nm"),
    "20nm": os.path.join(base_path, "20nm")
}
encoding_rule_file = os.path.join(base_path, "编号规则.xlsx")
output_file = os.path.join(base_path, "Lab总表.xlsx")

# 定义不同采样间距对应的数据行数
sampling_rows = {
    "5nm": 121,   # (800-200)/5 + 1
    "10nm": 61,   # (800-200)/10 + 1
    "20nm": 31    # (800-200)/20 + 1
}

# 2. 读取编号规则表，构建颜色属性字典
print("正在读取编号规则表...")
encoding_df = pd.read_excel(encoding_rule_file, sheet_name='Sheet1')

# 构建颜色编码到属性信息的映射字典
color_info_dict = {}
for idx, row in encoding_df.iterrows():
    color_code = row['编号']  # 如 C1-1
    # 将整行信息封装为字典
    color_attributes = {
        '编号': row['编号'],
        '颜料类别': row['颜料类别'],
        '颜料名称': row['颜料名称'],
        '目数': row['目数（#）'],
        '单价': row['单价（元/克）'],
        '胶水比例': row['胶水比例（胶：水）'],
        '调胶温度': row['调胶温度'],
        '调胶比': row['调胶比（颜料：胶）'],
        '稀释度': row['稀释度(颜料：稀释总液)'],
        '颜料配方': row['颜料配方']
    }
    color_info_dict[color_code] = color_attributes

print(f"已加载 {len(color_info_dict)} 个颜色编码的属性信息")

# 3. 遍历三个采样间距的文件夹，提取数据
all_data = []
print("\n开始处理数据文件（预计2880个文件）...")

for sampling, folder_path in folders.items():
    if not os.path.exists(folder_path):
        print(f"⚠️ 找不到文件夹: {folder_path}")
        continue
    
    print(f"\n正在处理 {sampling} 文件夹...")
    file_count = 0
    num_rows = sampling_rows[sampling]  # 获取该采样间距对应的数据行数
    
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.xls'):
            file_path = os.path.join(folder_path, file_name)
            label = os.path.splitext(file_name)[0]  # 如 C3-1+C7-2 或 C1-1
            
            try:
                # 解密并读取Excel文件
                decrypted_file = io.BytesIO()
                with open(file_path, "rb") as f:
                    office_file = msoffcrypto.OfficeFile(f)
                    office_file.load_key(password="VelvetSweatshop")
                    office_file.decrypt(decrypted_file)
                
                df = pd.read_excel(decrypted_file, engine='xlrd', header=None)
                
                # 提取Lab值（从第7行，索引为6）
                L_val = float(df.iloc[6, 12])  # M列
                a_val = float(df.iloc[6, 13])  # N列
                b_val = float(df.iloc[6, 14])  # O列
                
                # 提取光谱数据（从第10行开始，索引为9）
                # B列=波长, C列=反射率, D列=标准白板基线
                spectrum_data = []
                
                for i in range(9, 9 + num_rows):  # 从第10行（索引9）开始
                    if i < len(df):
                        wavelength = df.iloc[i, 1]  # B列：波长
                        reflectance = df.iloc[i, 2]  # C列：反射率
                        baseline = df.iloc[i, 3]     # D列：标准白板基线
                        
                        spectrum_data.append({
                            'wavelength': float(wavelength) if pd.notna(wavelength) else None,
                            'reflectance': float(reflectance) if pd.notna(reflectance) else None,
                            'baseline': float(baseline) if pd.notna(baseline) else None
                        })
                
                # 将光谱数据封装为JSON字符串
                spectrum_json = json.dumps(spectrum_data, ensure_ascii=False)
                
                # 解析Label，确定ColorA和ColorB
                if '+' in label:
                    # 混合色，如 C3-1+C7-2
                    colors = label.split('+')
                    color_a_code = colors[0].strip()
                    color_b_code = colors[1].strip()
                else:
                    # 单色，如 C1-1
                    color_a_code = label
                    color_b_code = label
                
                # 获取颜色属性信息
                color_a_info = color_info_dict.get(color_a_code, {})
                color_b_info = color_info_dict.get(color_b_code, {})
                
                # 将颜色属性封装为JSON字符串
                color_a_json = json.dumps(color_a_info, ensure_ascii=False)
                color_b_json = json.dumps(color_b_info, ensure_ascii=False)
                
                # 构建数据行
                row_data = {
                    'Label': label,
                    'Sampling': sampling,
                    'Spectrum': spectrum_json,
                    'L': L_val,
                    'a': a_val,
                    'b': b_val,
                    'ColorA': color_a_json,
                    'ColorB': color_b_json
                }
                
                all_data.append(row_data)
                file_count += 1
                
                if file_count % 100 == 0:
                    print(f"  已处理 {file_count} 个文件...")
                
            except Exception as e:
                print(f"❌ 处理文件 {file_name} 时出错: {e}")
    
    print(f"✓ {sampling} 文件夹完成，处理了 {file_count} 个文件")

# 4. 生成DataFrame并保存
print(f"\n数据提取完毕，共 {len(all_data)} 行数据")
print("正在生成Lab总表...")

if all_data:
    final_df = pd.DataFrame(all_data)
    
    # 按照指定列顺序排列
    final_df = final_df[['Label', 'Sampling', 'Spectrum', 'L', 'a', 'b', 'ColorA', 'ColorB']]
    
    final_df.to_excel(output_file, index=False, engine='openpyxl')
    
    print("-" * 60)
    print(f"✨ Lab总表已成功保存至：")
    print(f"   {output_file}")
    print(f"📊 总行数：{len(final_df)} 行")
    print(f"📋 列结构：Label | Sampling | Spectrum | L | a | b | ColorA | ColorB")
    print("-" * 60)
else:
    print("⚠️ 没有提取到任何有效数据，请检查文件路径和结构")
