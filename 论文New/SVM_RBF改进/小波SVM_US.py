import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from joblib import dump

# 核函数
def morlet_wavelet_kernel(X, Y, sigma=1.0, omega=5.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sqrt(((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2).sum(axis=2))
    return np.cos(omega * dists) * np.exp(-dists ** 2 / (2 * sigma ** 2))

def my_rbf_kernel(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    return np.exp(-dists / (2 * length_scale ** 2))

def combined_kernel(X, Y, wavelet_weight=0.5, rbf_weight=0.5, wavelet_sigma=1.0, wavelet_omega=5.0, rbf_length_scale=1.5):
    wavelet_output = morlet_wavelet_kernel(X, Y, sigma=wavelet_sigma, omega=wavelet_omega)
    rbf_output = my_rbf_kernel(X, Y, length_scale=rbf_length_scale)
    return wavelet_weight * wavelet_output + rbf_weight * rbf_output

def custom_kernel(X, Y):
    return combined_kernel(X, Y, wavelet_weight=0.5, rbf_weight=0.5, wavelet_sigma=1.0, wavelet_omega=5.0, rbf_length_scale=1.5)

def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

# 数据加载和预处理
data = pd.read_csv('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/ARGO_US.csv')
total_samples = len(data)
split_index = int(0.8 * total_samples)
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]
X_train = train_data.iloc[:, 1:]
y_train = train_data.iloc[:, 0]
X_test = test_data.iloc[:, 1:]
y_test = test_data.iloc[:, 0]
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SVM 和 GridSearchCV
param_grid = {
    'C': [100, 200, 300, 400, 500, 1000],
    'kernel': [custom_kernel]
}
svr = SVR()
grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

# 输出最佳参数
print(f"最佳参数: {grid_search.best_params_}")

# 使用最佳参数进行预测
best_svr = grid_search.best_estimator_
y_pred_best = best_svr.predict(X_test_scaled)

# 评估模型性能
r2_best, rmse_best, mae_best = evaluate_model(y_test, y_pred_best)
print(f"最佳组合核 R^2: {r2_best:.2f}, RMSE: {rmse_best:.2f}, MAE: {mae_best:.2f}")

# 保存模型和标准化对象
dump(best_svr, 'best_svr_combined_US小波.joblib')
dump(scaler, 'scaler_svm_US小波.joblib')

# 可视化真实值与预测值的对比
plt.figure(figsize=(18, 5))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('最佳组合核')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.tight_layout()
plt.show()
