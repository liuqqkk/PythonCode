import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 读取Excel文件
data = pd.read_excel("D:\PyCharm 2023.3.4\Code\pythonProject\Code\EX1.4.2\BB\predict\data\DOHBB_20151001_SVLR.xlsx")

# 计算相关系数
correlation_matrix = data.corr()

# 绘制相关性矩阵图
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("DOHBB_20151001_SVLR")
plt.savefig("DOHBB_20151001_SVLR.png")
plt.show()
