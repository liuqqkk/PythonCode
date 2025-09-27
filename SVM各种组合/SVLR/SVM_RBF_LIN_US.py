import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from joblib import dump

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
    sigmoid_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel(X, Y, length_scale=1.5)
    return 0.3*linear_kernel + 0.7*rbf_kernel

# 数据加载
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.5* total_samples)

# 手动划分训练集和测试集
X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化处理
#scaler = StandardScaler()#SS
#scaler = MinMaxScaler()#MMS
scaler = RobustScaler()#RS
#scaler = PowerTransformer()#PT
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义评估函数
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

# 定义更广泛的参数网格
param_grid = {
    'C': [1000],
    #'gamma': [0.001],
    'gamma': ['scale'],
    'epsilon': [0.1],
    'tol': [0.1],
    'verbose': [True],
    'cache_size': [10240],
    'kernel': [combined_kernel]
}

# 使用 GridSearchCV 进行参数调优
svr = SVR()
grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

# 输出最佳参数
print(f"最佳参数: {grid_search.best_params_}")

# 使用最佳参数进行预测
best_svr = grid_search.best_estimator_
y_pred_best = best_svr.predict(X_test_scaled)

# 计算最佳模型的评估指标
r2_best, rmse_best, mae_best = evaluate_model(y_test, y_pred_best)

print(f"最佳组合核 R^2: {r2_best:.3f}, RMSE: {rmse_best:.3f}, MAE: {mae_best:.3f}")

# 保存模型和标准化对象
dump(best_svr, 'svlr_US_RS.joblib')
dump(scaler, 'scaler_svlr_US_RS.joblib')

'''# 可视化真实值与预测值的对比
plt.figure(figsize=(18, 5))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('最佳组合核')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.tight_layout()
plt.show()'''
