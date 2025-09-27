import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 加载 Excel 文件
df = pd.read_excel('1.xlsx')

# 设置 seaborn 的风格
sns.set(style="whitegrid")

# 定义一个自定义函数，在对角线上绘制线形图
def diag_line_plot(x, **kwargs):
    sns.lineplot(x=x, y=x, **kwargs)

# 使用 PairGrid 以便于更好地控制 pairplot
grid = sns.PairGrid(df)
grid = grid.map_upper(sns.scatterplot)  # 在上三角绘制散点图
grid = grid.map_diag(sns.kdeplot)  # 在对角线上绘制线形图
grid = grid.map_lower(sns.scatterplot)  # 在下三角绘制核密度估计图

for ax in grid.axes.flatten():
    ax.set_xlabel(ax.get_xlabel(), fontsize=20)  # 设置 X 轴标题和字体大小
    ax.set_ylabel(ax.get_ylabel(), fontsize=20)  # 设置 Y 轴标题和字体大小

#for ax, title in zip(grid.axes.flatten(), df.columns):
 #   ax.set_title(title, fontsize=16)

plt.savefig('遥感相关性矩阵图.png', dpi=300)
# 显示图形
#plt.show()
