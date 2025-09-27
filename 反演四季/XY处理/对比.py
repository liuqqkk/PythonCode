import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# 文件名和对应的列名
files = [
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO_US.xlsx', 'DOH'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\RF_US_ALL.xlsx', 'RF'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\HGB_US_ALL.xlsx', 'HGB'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\MLP_US_ALL.xlsx', 'MLP'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\RBF_US_ALL.xlsx', 'RBF'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\LIN_US_ALL.xlsx', 'LIN'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\POLY_US_ALL.xlsx', 'POLY'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\RBF_LIN_US_ALL.xlsx', 'RBF_LIN'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\VOTING_US_ALL.xlsx', 'VOTING'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\VOTINGNEW_US_ALL.xlsx', 'VOTINGNEW'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\TREE_US_ALL.xlsx', 'TREE'),
    (r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL\XGB_US_ALL.xlsx', 'XGB')
]

# 创建一个空的DataFrame
combined_data = pd.DataFrame()

# 读取每个文件的第一列并添加到DataFrame中
for file, col_name in files:
    data = pd.read_excel(file, usecols=[0])  # 只读取第一列
    combined_data[col_name] = data.iloc[:, 0]  # 将第一列添加到DataFrame

# 保存到新的Excel文件
combined_data.to_excel('US对比.xlsx', index=False)

# 初始化统计结果列表
stats = []

# 计算R²、RMSE和MAE
first_col = combined_data.iloc[:, 0]  # 第一列数据
for col in combined_data.columns[1:]:
    y_true = combined_data[col]
    r_squared = r2_score(first_col, y_true)
    rmse = np.sqrt(mean_squared_error(first_col, y_true))
    mae = mean_absolute_error(first_col, y_true)

    stats.append({'列名': col, 'R²': r_squared, 'RMSE': rmse, 'MAE': mae})

# 创建统计结果的DataFrame
stats_df = pd.DataFrame(stats)

# 保存统计结果到Excel
stats_df.to_excel('US统计结果.xlsx', index=False)

# 绘制相关性图
correlation_matrix = combined_data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', square=True)
plt.title('相关性图')
plt.savefig('US对比.png')
plt.show()
