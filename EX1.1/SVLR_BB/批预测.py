import pandas as pd
from joblib import load
import os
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
    return 0.3 * linear_kernel + 0.7 * rbf_kernel

# 路径设置
input_folder = r'E:\AOcean\a_daima\Predict_BB\predict_all\ALL\150901_151006'  # 输入文件夹路径
output_folder = r'E:\AOcean\a_daima\Predict_BB\predict_all\fanyan\150901_151006'  # 输出文件夹路径
scaler_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_BB\scaler_svlr_BB.joblib'
model_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_BB\svlr_BB.joblib'

# 加载标准化对象和模型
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
        reference = pd.read_excel(file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

        # 步骤2: 预处理数据
        X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征
        X_new_std = scaler_loaded.transform(X_new)

        # 步骤3: 预测
        predictions_rbf = svr_rbf.predict(X_new_std)
        predictions_rbf = pd.DataFrame({"DOH": predictions_rbf})

        # 合并预测结果和参考数据
        combined = pd.concat([predictions_rbf, reference], axis=1)

        # 保存结果到Excel文件
        output_file = os.path.join(output_folder, f'{filename}')
        combined.to_excel(output_file, index=False)

        print(f"文件 {filename} 的预测已完成并保存到 {output_file}")

print("所有文件处理完成！")
