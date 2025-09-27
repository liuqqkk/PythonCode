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
new_data_path = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO_BB_YAOGAN.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM_RBF改进\scaler_svlr_BB.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
svr_rbf = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM_RBF改进\svlr_BB.joblib')  # 请替换为实际路径

# 进行预测
predictions_rbf = svr_rbf.predict(X_new_std)

# 输出预测结果
predictions_rbf = pd.DataFrame({"doh": predictions_rbf})

combined = pd.concat([predictions_rbf, reference], axis=1)

# 保存预测结果到Excel文件
combined.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO\BB\YAOGAN_BB_SVLR.xlsx', index=False)
