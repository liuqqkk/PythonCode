import pandas as pd
from joblib import load
import os
from sklearn.preprocessing import StandardScaler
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
def combined_kernel(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel(X, Y, length_scale=1.5)
    return 0.3 * linear_kernel + 0.7 * rbf_kernel


# 路径设置
input_folder = r'E:\AOcean\a_daima\Predict_US\predict_all\ALL\180114_180310'  # 输入文件夹路径
output_folder = r'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\180114_180310'  # 输出文件夹路径
scaler_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_US\scaler_svlr_US.joblib'
model_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_US\svlr_US.joblib'

# 加载标准化对象和模型（在循环外加载一次）
scaler_loaded = load(scaler_path)
svr_rbf = load(model_path)

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 批量处理文件
for filename in os.listdir(input_folder):
    if filename.endswith('.xlsx'):
        # 步骤1: 加载数据
        file_path = os.path.join(input_folder, filename)
        new_data = pd.read_excel(file_path)
        reference = new_data.iloc[:, :13]  # 假设参考数据为前12列

        # 初始化一个空的DataFrame来逐批存储预测结果
        all_predictions = pd.DataFrame()

        # 步骤2: 分批标准化和预测
        chunk_size = 5000  # 根据内存情况设定批次大小
        for start in range(0, new_data.shape[0], chunk_size):
            end = min(start + chunk_size, new_data.shape[0])
            X_new = new_data.iloc[start:end, 1:]  # 假设第一列不是特征
            X_new_std = scaler_loaded.transform(X_new)

            # 步骤3: 预测
            predictions_rbf = svr_rbf.predict(X_new_std)
            predictions_chunk = pd.DataFrame({"DOH": predictions_rbf})

            # 合并预测结果和参考数据
            combined_chunk = pd.concat([predictions_chunk, reference.iloc[start:end, 1:].reset_index(drop=True)], axis=1)

            # 添加到总的DataFrame
            all_predictions = pd.concat([all_predictions, combined_chunk], ignore_index=True)

            # 释放内存
            del X_new, X_new_std, predictions_rbf, predictions_chunk, combined_chunk
            gc.collect()

        # 保存结果到Excel文件
        output_file = os.path.join(output_folder, f'{filename}')
        all_predictions.to_excel(output_file, index=False)

        print(f"文件 {filename} 的预测已完成并保存到 {output_file}")

        # 释放内存
        del new_data, reference, all_predictions
        gc.collect()

print("所有文件处理完成！")
