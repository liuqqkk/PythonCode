import pandas as pd
from joblib import load
from sklearn.preprocessing import StandardScaler
import numpy as np
import os

# 自定义高斯核函数（RBF）
def my_rbf_kernel(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    K = np.exp(-dists / (2 * length_scale ** 2))
    return K

# 自定义组合核函数
def combined_kernel(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel(X, Y, length_scale=1.5)
    return 0.3 * linear_kernel + 0.7 * rbf_kernel

# 加载标准化对象
scaler_loaded = load('scaler_svlr_US.joblib')

# 加载模型
svr_rbf = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM_RBF改进/svlr_US.joblib')

# 文件夹路径
folder_path = r'F:\AAAocean\a_daima\Predict_California\predict_all\ALL'  # 请替换为实际路径
output_folder = r'F:\AAAocean\a_daima\Predict_California\predict_all\fanyan\0307'  # 输出结果文件夹

# 确保输出文件夹存在
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历所有 Excel 文件
for file_name in os.listdir(folder_path):
    if file_name.endswith('.xlsx'):
        # 步骤1: 加载新数据
        new_data_path = os.path.join(folder_path, file_name)
        new_data = pd.read_excel(new_data_path)

        # 将列名转换为小写以匹配训练时的数据格式（如果有需要的话）
        new_data.columns = new_data.columns.str.lower()

        # 步骤2: 预处理新数据（假设第一列是我们要替换的）
        X_new = new_data.iloc[:, 1:]  # 除了第一列，其他列作为特征
        X_new_std = scaler_loaded.transform(X_new)

        # 步骤3: 进行预测
        predictions_rbf = svr_rbf.predict(X_new_std)

        # 步骤4: 将预测结果替换原来的第一列
        new_data.iloc[:, 0] = predictions_rbf

        # 步骤5: 保存预测结果到新的 Excel 文件中
        output_file_path = os.path.join(output_folder, f'SVLR{file_name}')
        new_data.to_excel(output_file_path, index=False)
