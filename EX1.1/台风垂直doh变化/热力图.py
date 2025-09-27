import matplotlib
matplotlib.use('TkAgg')  # 更改后端，如有需要

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LinearSegmentedColormap

###主要是用于调整colormap颜色
# 定义颜色列表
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

# 设置字体和负号显示（防止图片乱码）
matplotlib.rcParams['font.family'] = 'SimHei'  # 设置中文字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 读取数据
df = pd.read_excel('2003-2023DO差值(1).xlsx')

# 设置 '深度' 列为索引（y轴）
df.set_index('深度', inplace=True)

# 确保深度索引是数值类型，并排序
df.index = pd.to_numeric(df.index, errors='coerce')
df.sort_index(inplace=True)

# 对列名进行处理，去掉最后 9 个字符（x轴标签）
df.columns = df.columns.str.slice(stop=-9)

vmin = -200
vmax = 200

# 绘制热力图，使用自定义的 colormap 对象
plt.figure(figsize=(20, 10))  # 调整图表大小
sns.heatmap(df, cmap=custom_cmap, vmin=vmin, vmax=vmax, annot=False, xticklabels=False, yticklabels=False, linewidths=0)#linwidths是取消内部的边框

# 添加最外层边框
plt.gca().spines['top'].set_visible(True)
plt.gca().spines['right'].set_visible(True)
plt.gca().spines['bottom'].set_visible(True)
plt.gca().spines['left'].set_visible(True)

plt.gca().spines['top'].set_linewidth(1)
plt.gca().spines['right'].set_linewidth(1)
plt.gca().spines['bottom'].set_linewidth(1)
plt.gca().spines['left'].set_linewidth(1)

# 自定义 X 轴标签
x_labels = df.columns
x_ticks = np.arange(len(x_labels))
plt.xticks(ticks=x_ticks, labels=x_labels, rotation=90, fontsize=12)

# 定义深度范围和间隔
y_start = 0     # 起始深度
y_end = 200     # 结束深度
y_interval = 10 # 间隔

# 创建深度刻度和标签
depth_ticks = np.arange(y_start, y_end + y_interval, y_interval)

# 将深度值映射到数据索引
depth_values = df.index.values
y_ticks = []
for depth in depth_ticks:
    idx = np.where(depth_values == depth)[0]
    if len(idx) > 0:
        y_ticks.append(idx[0])
    else:
        idx = np.argmin(np.abs(depth_values - depth))
        y_ticks.append(idx)

# 设置 Y 轴刻度和标签
y_labels = ['{:.0f}'.format(depth) for depth in depth_ticks]
plt.yticks(ticks=y_ticks, labels=y_labels, fontsize=12)

# 反转 Y 轴（如果需要）
#plt.gca().invert_yaxis()

plt.subplots_adjust(bottom=0.3)  # 增加底部边距

# 添加标题和轴标签
plt.title('台风过境前后不同深度氧气的变化图', fontsize=16)
plt.xlabel('台风', fontsize=14)
plt.ylabel('深度 (m)', fontsize=14)

# 显示图表
plt.show()
