import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.formula.api import ols

# 请确保将此处的文件路径更改为指向您实际Excel文件的路径
df = pd.read_excel('遥感DOH.xlsx')

# 设置 seaborn 的风格
sns.set(style="whitegrid")

# 创建一个画布和多个子图
fig, axs = plt.subplots(2, 2, figsize=(18, 10))  # 根据您数据的需要，调整子图布局

# 创建一个包含足够多子图的画布，以容纳所有变量
#fig, axs = plt.subplots(3, 3, figsize=(18, 15))  # 调整为3行3列


# 对每个变量与DOH进行回归分析并绘图
for i, var in enumerate(df.columns.drop('DOH')):
    ax = axs.flat[i]
    sns.regplot(x=var, y='DOH', data=df, ax=ax, scatter_kws={'s': 10})

    # 使用 OLS 进行回归分析
    model = ols(f'DOH ~ {var}', data=df).fit()

    # 获取回归方程信息
    intercept, slope = model.params
    r_value = model.rsquared
    p_value = model.pvalues[1]

    # 在图中注释回归方程和R²
    ax.annotate(f'y = {slope:.4f}x + {intercept:.4f}\n'
                f'R² = {r_value:.2f}, p = {p_value:.4f}',
                xy=(0.05, 0.95), xycoords='axes fraction',
                ha='left', va='top', fontsize=10, bbox=dict(boxstyle="round", alpha=0.5))

# 在绘制完所有变量后，隐藏剩余的子图轴
#for j in range(i+1, 9):  # 从上一个循环结束的地方开始，到9个子图结束
#    axs.flat[j].set_visible(False)  # 隐藏剩余的子图轴


# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('遥感回归图.png', dpi=300)

# 显示图片
plt.show()
