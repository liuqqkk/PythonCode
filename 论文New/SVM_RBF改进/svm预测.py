import pandas as pd
from joblib import load
from sklearn.preprocessing import StandardScaler
import numpy as np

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
    return 0.3* linear_kernel + 0.7*rbf_kernel

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/Predict_California/Predict/US20161201.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load('scaler_svlr_US.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
svr_rbf = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM_RBF改进/best_svlr_US.joblib')  # 请替换为实际路径

# 进行预测
predictions_rbf = svr_rbf.predict(X_new_std)

# 输出预测结果
predictions_rbf = pd.DataFrame({"Rbf": predictions_rbf})

# 保存预测结果到Excel文件
predictions_rbf.to_excel('F:/AAAocean/a_daima/Predict_California/Predict/20161201SVM1.xlsx', index=False)
