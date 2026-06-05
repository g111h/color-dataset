import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# ================= 0. 配置 Matplotlib 中文字体 =================
# 确保生成的图中正常显示中文
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# ================= 1. 定义路径 =================
# 输入的精准集成总表路径
excel_path = r"E:\桌面\颜料数据集\数据集——频谱计算器电子表格\数据集_精准集成总表_带颜色预览.xlsx"
# 输出目录
output_dir = r"E:\桌面\颜料数据集\数据集——总览"
# 输出图片的文件名
output_file_pca = os.path.join(output_dir, "总览散布图PCA.svg")
output_file_tsne = os.path.join(output_dir, "总览散布图t-SNE.svg")

print(">>> 正在检查并创建输出文件夹...")
os.makedirs(output_dir, exist_ok=True)

# ================= 2. 读取数据 =================
print(f">>> 正在读取总表数据 (约17280行)，请稍候...\n{excel_path}")
df = pd.read_excel(excel_path)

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

# ================= 3. 运行 PCA 降维并绘图 =================
print("\n>>> [1/2] 正在运行 PCA 降维算法...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

print(f">>> PCA 解释方差比: {pca.explained_variance_ratio_}")
print(">>> 正在绘制并保存 PCA 散布图...")

fig_pca, ax_pca = plt.subplots(figsize=(10, 8))
ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=60, edgecolors="none", alpha=0.8)
ax_pca.set_title("颜料数据集总览分布散布图 (PCA降维)", fontsize=15, fontweight='bold')
ax_pca.set_xlabel("PCA 维度 1", fontsize=12)
ax_pca.set_ylabel("PCA 维度 2", fontsize=12)
ax_pca.spines['top'].set_visible(False)
ax_pca.spines['right'].set_visible(False)
plt.tight_layout()

# 保存 PCA SVG图
fig_pca.savefig(output_file_pca, format='svg', dpi=300)
plt.close(fig_pca)
print(f"✨ PCA图已保存至: {output_file_pca}")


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
fig_tsne, ax_tsne = plt.subplots(figsize=(10, 8))
ax_tsne.scatter(X_tsne[:, 0], X_tsne[:, 1], c=colors, s=60, edgecolors="none", alpha=0.8)
ax_tsne.set_title("颜料数据集总览分布散布图 (t-SNE降维)", fontsize=15, fontweight='bold')
ax_tsne.set_xlabel("t-SNE 维度 1", fontsize=12)
ax_tsne.set_ylabel("t-SNE 维度 2", fontsize=12)
ax_tsne.spines['top'].set_visible(False)
ax_tsne.spines['right'].set_visible(False)
plt.tight_layout()

# 保存 t-SNE SVG图
fig_tsne.savefig(output_file_tsne, format='svg', dpi=300)
plt.close(fig_tsne)
print(f"✨ t-SNE图已保存至: {output_file_tsne}")

print("\n" + "="*50)
print("🎉 所有操作完成，已成功生成两张矢量散布图！")
