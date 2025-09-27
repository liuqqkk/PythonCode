import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

###主要是用于调整colormap颜色

'''colors = [
    "#6a0624", "#8b0824", "#b71c2c", "#feab88",
    "#fbd2bc", "#ffffff", "#c7e0ed",
    "#6fafd2", "#327db7", "#134b87", "#053061"
]'''

colors = [
    "#0505fa", "#1a90ff", "#14e4ff", "#ffffff", "#f5ab56", "#ff6d2e", "#fa0505"
]

# 创建 LinearSegmentedColormap
# 定义这个自定义的colormap为rbo
custom_cmap = LinearSegmentedColormap.from_list("RBO", colors)

# 读取Excel文件
data = pd.read_excel(r"E:\Data\ENSO\enso_index1.xlsx",sheet_name="Sheet3")

# 计算相关系数
correlation_matrix = data.corr()

# 设置字体大小
plt.figure(figsize=(10, 8.5))  # 调整图表大小
sns.set(font_scale=1.2)  # 设置热图整体字体大小
heatmap = sns.heatmap(
    correlation_matrix,
    annot=True,
    #cmap=custom_cmap,
    cmap='coolwarm',
    fmt=".2f",
    annot_kws={"size": 10}  # 设置数字标注字体大小
)

# 设置标题和标签字体
plt.title("BGC-ARGO Data of ENSO", fontsize=18)  # 标题字体大小
plt.xticks(fontsize=12)  # x轴标签字体大小
plt.yticks(fontsize=12)  # y轴标签字体大小

# 保存图片并显示
plt.savefig("DATA_ENSO.png")
plt.show()