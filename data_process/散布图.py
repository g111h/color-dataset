# -*- coding: utf-8 -*-
"""
颜料数据集 - 总体色彩分布降维散布图 (PCA & t-SNE)
结构适配版：读取 data_analysis/训练集_集成总表.csv，严格输出到 data_image/ 目录
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from pathlib import Path

from paper_figure_layout import (
    adaptive_scatter_size,
    finalize_half_width_axis,
    make_half_width_figure,
    save_svg_png,
)

# ================= 1. 严格路径定位 =================
# 脚本位于 data_process，所以上一级就是项目根目录
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# 严格按照规范定义数据输入与图片输出文件夹
DATA_ANALYSIS_DIR = PROJECT_ROOT / 'data_analysis'
OUTPUT_DIR = PROJECT_ROOT / 'data_image'

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file_pca_svg = OUTPUT_DIR / "总览散布图PCA.svg"
output_file_pca_png = OUTPUT_DIR / "总览散布图PCA.png"
output_file_tsne_svg = OUTPUT_DIR / "总览散布图t-SNE.svg"
output_file_tsne_png = OUTPUT_DIR / "总览散布图t-SNE.png"

print(f"项目根目录: {PROJECT_ROOT}")
print(f"数据读取目录: {DATA_ANALYSIS_DIR}")
print(f"图片输出目录: {OUTPUT_DIR}")

# ================= 1.5 万能 CSV 读取器 =================
def load_dataset(directory, keyword):
    for ext in ["*.csv", "*.xlsx", "*.xls"]:
        for file_path in directory.glob(ext):
            if keyword in file_path.name:
                print(f"成功匹配数据文件: {file_path.name}")
                if file_path.suffix == '.csv':
                    for enc in ['utf-8-sig', 'gbk', 'utf-8']:
                        try:
                            df = pd.read_csv(file_path, encoding=enc)
                            df.columns = df.columns.str.strip() # 深度清洗表头空格
                            return df
                        except UnicodeDecodeError:
                            continue
                else:
                    df = pd.read_excel(file_path)
                    df.columns = df.columns.str.strip()
                    return df
    raise FileNotFoundError(f"致命错误：在 '{directory.name}' 未找到包含 '{keyword}' 的表！")

# ================= 2. 读取数据 =================
print("\n" + "=" * 50)
print(">>> 正在读取总表数据，请稍候...")
df = load_dataset(DATA_ANALYSIS_DIR, "训练集_集成总表")

# 定义要提取的 RGB 列名
rgb_cols = ["R(Red)", "G(Green)", "B(Blue)"]

print(">>> 正在清理并提取 RGB 数据...")
# 删除包含空值的行
df_colors = df.dropna(subset=rgb_cols).copy()
print(f">>> 有效颜色数据行数: {len(df_colors)}")

# 提取特征矩阵 (RGB值)
X = df_colors[rgb_cols].values
# 获取用于散点图着色的归一化 RGB 颜色数组 (Matplotlib 要求在 0-1 之间)
colors = X / 255.0
effective_color_count = int(df_colors[rgb_cols].drop_duplicates().shape[0])
print(f">>> 去重后的有效颜色数: {effective_color_count}")

# ================= 3. 运行 PCA 降维并绘图 =================
print("\n>>> [1/2] 正在运行 PCA 降维算法...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

print(f">>> PCA 解释方差比: {pca.explained_variance_ratio_}")
print(">>> 正在绘制并保存 PCA 散布图...")

fig_pca, ax_pca = make_half_width_figure()
pca_point_size = adaptive_scatter_size(fig_pca, ax_pca, effective_color_count)
ax_pca.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=colors,
    s=pca_point_size,
    edgecolors="none",
    alpha=0.72,
)
ax_pca.set_title("PCA Projection")
ax_pca.set_xlabel("Principal Component 1")
ax_pca.set_ylabel("Principal Component 2")
finalize_half_width_axis(fig_pca, ax_pca)

# 保存 PCA SVG/PNG
save_svg_png(fig_pca, output_file_pca_svg, output_file_pca_png)
plt.close(fig_pca)
print(f"PCA图已保存至: {output_file_pca_svg.name}, {output_file_pca_png.name}")


# ================= 4. 运行 t-SNE 降维并绘图 =================
print("\n>>> [2/2] 正在运行 t-SNE 降维算法 (数据量较大，大概需要1-3分钟，请耐心等待)...")
tsne = TSNE(
    n_components=2, 
    random_state=42, 
    init="pca", 
    learning_rate="auto", 
    perplexity=30, 
    verbose=1  # 打印迭代过程
)
X_tsne = tsne.fit_transform(X)

print(">>> 正在绘制并保存 t-SNE 散布图...")
fig_tsne, ax_tsne = make_half_width_figure()
tsne_point_size = adaptive_scatter_size(fig_tsne, ax_tsne, effective_color_count)
ax_tsne.scatter(
    X_tsne[:, 0], X_tsne[:, 1],
    c=colors,
    s=tsne_point_size,
    edgecolors="none",
    alpha=0.72,
)
ax_tsne.set_title("t-SNE Projection")
ax_tsne.set_xlabel("t-SNE Dimension 1")
ax_tsne.set_ylabel("t-SNE Dimension 2")
finalize_half_width_axis(fig_tsne, ax_tsne)

# 保存 t-SNE SVG/PNG
save_svg_png(fig_tsne, output_file_tsne_svg, output_file_tsne_png)
plt.close(fig_tsne)
print(f"t-SNE图已保存至: {output_file_tsne_svg.name}, {output_file_tsne_png.name}")

print("\n" + "="*50)
print(f"所有操作完成，已成功生成两组 SVG/PNG 散布图至 {OUTPUT_DIR.name} 目录！")
