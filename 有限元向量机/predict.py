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
    return 0.3 * linear_kernel + 0.7 * rbf_kernel


# 定义函数用于网格化和聚合特征
def preprocess_new_data(new_data):
    # 网格化
    new_data['lat_bin'] = (new_data['lat'] // 1).astype(int)
    new_data['lon_bin'] = (new_data['lon'] // 1).astype(int)

    # 聚合统计特征
    grid_features = new_data.groupby(['lat_bin', 'lon_bin']).agg({
        'chl': ['mean', 'std'],
        'sst': ['mean', 'std'],
        'sss': ['mean', 'std'],
        'sla': ['mean', 'std'],
        'windspeed': ['mean', 'std'],
        'windstress': ['mean', 'std'],
        'doh': ['mean'],
        'spring': ['mean'],
        'summer': ['mean'],
        'autumn': ['mean'],
        'winter': ['mean']
    }).reset_index()

    # 重命名列名
    grid_features.columns = [
        'lat_bin', 'lon_bin',
        'chl_mean', 'chl_std',
        'sst_mean', 'sst_std',
        'sss_mean', 'sss_std',
        'sla_mean', 'sla_std',
        'windspeed_mean', 'windspeed_std',
        'windstress_mean', 'windstress_std',
        'doh_mean',
        'spring_mean',
        'summer_mean',
        'autumn_mean',
        'winter_mean'
    ]

    # 填充缺失值
    grid_features.fillna(grid_features.mean(), inplace=True)

    # 定义特征
    X_new = grid_features.drop(['lat_bin', 'lon_bin', 'doh_mean'], axis=1)

    return X_new, grid_features[['lat_bin', 'lon_bin']]


# 步骤1: 加载新数据
new_data_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\有限元向量机\DOHUS201612.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)
reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_new, grid_info = preprocess_new_data(new_data)

# 加载之前保存的标准化对象
scaler_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\有限元向量机\scaler_svr_custom_kernel_model.joblib'  # 请替换为实际路径
scaler_loaded = load(scaler_path)

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
model_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\有限元向量机\svr_custom_kernel_model.joblib'  # 请替换为实际路径
svr_model = load(model_path)

# 进行预测
predictions = svr_model.predict(X_new_std)

# 步骤4: 组织和保存预测结果
# 将预测结果与网格信息结合
predictions_df = pd.DataFrame({
    'lat_bin': grid_info['lat_bin'],
    'lon_bin': grid_info['lon_bin'],
    'Predicted_DOH': predictions
})

# 如果需要将网格编号转换回实际经纬度，可以添加以下步骤（可选）
# 假设每个bin代表1度
predictions_df['lat'] = predictions_df['lat_bin'] + 0.125  # 中心点
predictions_df['lon'] = predictions_df['lon_bin'] + 0.125

# 保存预测结果到Excel文件
output_path = r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\有限元向量机\201612US_YXYSVR.xlsx'  # 请替换为实际路径
predictions_df.to_excel(output_path, index=False)



print("预测已完成并保存至:", output_path)