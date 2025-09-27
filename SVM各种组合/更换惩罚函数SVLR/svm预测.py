import pandas as pd
from joblib import load
import numpy as np
import gc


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
def combined_kernel(X, Y, length_scale=1.5, linear_weight=0.3, rbf_weight=0.7):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel(X, Y, length_scale=length_scale)
    return linear_weight * linear_kernel + rbf_weight * rbf_kernel


# 步骤1: 加载新数据
new_data_path = R'E:\AOcean\a_daima\Predict_US\predict_all\ALL\161020_161117\DOHUS_20161101.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)
reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 加载标准化对象和模型
scaler_loaded = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\SVM各种组合\非线性变换SVLR\scaler_svlr_US_RS.joblib')
svr_rbf = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\SVM各种组合\非线性变换SVLR\svlr_US_RS.joblib')  # 请替换为实际路径

# 初始化一个空的DataFrame来逐批存储预测结果
all_predictions = pd.DataFrame()

# 步骤2: 分批标准化和预测
chunk_size = 5000  # 根据内存情况设定批次大小
for start in range(0, new_data.shape[0], chunk_size):
    end = min(start + chunk_size, new_data.shape[0])

    # 获取当前批次的特征数据并进行标准化
    X_new = new_data.iloc[start:end, 1:]  # 假设第一列不是特征
    X_new_std = scaler_loaded.transform(X_new)

    # 步骤3: 预测
    predictions_rbf = svr_rbf.predict(X_new_std)
    predictions_rbf_pred = np.exp(predictions_rbf)
    predictions_chunk = pd.DataFrame({"DOH": predictions_rbf_pred})

    # 合并预测结果和参考数据
    combined_chunk = pd.concat([predictions_chunk, reference.iloc[start:end, :].reset_index(drop=True)], axis=1)

    # 将当前批次的预测结果添加到总的DataFrame
    all_predictions = pd.concat([all_predictions, combined_chunk], ignore_index=True)

    # 释放内存
    del X_new, X_new_std, predictions_rbf, predictions_chunk, combined_chunk
    gc.collect()

# 步骤4: 保存最终的结果到Excel文件
all_predictions.to_excel(R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\scaler_log\20161101US_SVLR_logRS.xlsx', index=False)

# 清理内存
del all_predictions
gc.collect()