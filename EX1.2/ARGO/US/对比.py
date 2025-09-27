import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
import numpy as np

# 文件名列表
files = [
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO_US.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_hgb.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_lin.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_mlp.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_poly.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_rbf.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_rfb.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_SVLR.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_TREE.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_voting.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_votingnew.xlsx',
    r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO\US\201612US_XGB.xlsx'
]

# 创建一个空的DataFrame
combined_data = pd.DataFrame()

# 读取每个文件的第一列并添加到DataFrame中
for file in files:
    try:
        # 读取数据
        data = pd.read_excel(file, usecols=[0])  # 只读取第一列
        # 获取第一列的名称
        col_name = data.columns[0]
        # 将第一列添加到DataFrame
        combined_data[col_name] = data.iloc[:, 0]
    except Exception as e:
        print(f"读取文件 {file} 时出错: {e}")

# 保存到新的Excel文件
combined_data.to_excel('US对比.xlsx', index=False)

# 初始化统计结果列表
stats = []

# 计算R²、RMSE、MAE、MB和SROCC
first_col = combined_data.iloc[:, 0]  # 第一列数据
for col in combined_data.columns[1:]:
    y_true = combined_data[col]
    r_squared = r2_score(first_col, y_true)
    rmse = np.sqrt(mean_squared_error(first_col, y_true))
    mae = mean_absolute_error(first_col, y_true)
    mb = np.mean(y_true - first_col)  # 计算MB
    srocc, _ = spearmanr(first_col, y_true)  # 计算SROCC

    stats.append({'列名': col, 'R²': r_squared, 'RMSE': rmse, 'MAE': mae, 'MB': mb, 'SROCC': srocc})

# 创建统计结果的DataFrame
stats_df = pd.DataFrame(stats)

# 保存统计结果到Excel
stats_df.to_excel('US统计结果.xlsx', index=False)

# 绘制相关性图
correlation_matrix = combined_data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', square=True)
plt.title('US相关性图')
plt.savefig('US对比.png')
plt.show()
