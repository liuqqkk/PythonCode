import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 自定义高斯核函数1（RBF）
def my_rbf_kernel1(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    K = np.exp(-dists / (2 * length_scale ** 2))
    return K

# 自定义组合核函数
def combined_kernel1(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel1(X, Y, length_scale=1.5)
    return 0.3*linear_kernel + 0.7*rbf_kernel

# 步骤1: 加载新数据
new_data_path = R'E:\AOcean\a_daima\Predict_US\predict_all\ALL\161020_161117\DOHUS_20161101.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\VOTING改进\scaler_voting_US_with_custom_kernel.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
voting = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\VOTING改进\voting_US_with_custom_kernel.joblib')  # 请替换为实际路径

predictions_voting = voting.predict(X_new_std)

# 输出预测结果
predictions_df = pd.DataFrame({
    "DOH": predictions_voting
})

combined = pd.concat([predictions_df, reference], axis=1)

# 保存预测结果到Excel文件
combined.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\反演\20161101US_votingnew.xlsx', index=False)

