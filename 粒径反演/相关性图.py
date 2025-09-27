import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 读取Excel文件
data = pd.read_excel(r"D:\PyCharm 2023.3.4\代码\pythonProject\代码\粒径反演\2.xlsx")

# 计算相关系数
correlation_matrix = data.corr()

# 绘制相关性矩阵图
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("data_California")
plt.savefig("DATA_US.png")
plt.show()
