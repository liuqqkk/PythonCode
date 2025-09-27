import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib
import matplotlib.pyplot as plt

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

# 定义评估函数
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

# Step 1: 读取并处理数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/实验/ARGO_US.xlsx')
#data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演TNP150/ARGO_US_150.xlsx')

# 对数据进行网格化
data['lat_bin'] = (data['lat'] // 0.125).astype(int)
data['lon_bin'] = (data['lon'] // 0.125).astype(int)

#data['lat_bin'] = pd.cut(data['lat'], bins=30, labels=False)
#data['lon_bin'] = pd.cut(data['lon'], bins=30, labels=False)

# 聚合统计特征
grid_features = data.groupby(['lat_bin', 'lon_bin']).agg({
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

# Step 3: 定义特征和目标变量
X = grid_features.drop(['lat_bin', 'lon_bin', 'doh_mean'], axis=1)
y = grid_features['doh_mean']

# Step 4: 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.5, random_state=42)

# Step 6: 定义参数网格并使用 GridSearchCV 进行调参
param_grid = {
    'C': [1.0, 5, 10, 50, 100],
    'epsilon': [1, 0.5, 0.1, 0.01, 0.001],
    'tol': [0.001, 0.005, 0.01, 0.05, 0.1],
    'kernel': [combined_kernel]
}

svr = SVR()
grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

# 输出最佳参数
print("最佳参数: ", grid_search.best_params_)

# 使用最佳模型进行预测
best_svr = grid_search.best_estimator_
y_train_pred = best_svr.predict(X_train)
y_test_pred = best_svr.predict(X_test)

# 计算评价指标
train_r2, train_rmse, train_mae = evaluate_model(y_train, y_train_pred)
test_r2, test_rmse, test_mae = evaluate_model(y_test, y_test_pred)

# 输出结果
print("训练集表现: R²={:.3f}, RMSE={:.3f}, MAE={:.3f}".format(train_r2, train_rmse, train_mae))
print("测试集表现: R²={:.3f}, RMSE={:.3f}, MAE={:.3f}".format(test_r2, test_rmse, test_mae))

# 保存模型和标准化器
model_path = 'svr_custom_kernel_model.joblib'
scaler_path = 'scaler_svr_custom_kernel_model.joblib'
joblib.dump(best_svr, model_path)
joblib.dump(scaler, scaler_path)
print("模型已保存至:", model_path)
print("标准化器已保存至:", scaler_path)

# 可视化真实值与预测值对比
plt.figure(figsize=(10, 5))
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('最佳组合核模型预测结果对比')
plt.tight_layout()
plt.show()