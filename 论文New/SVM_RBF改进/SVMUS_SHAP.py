import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import StandardScaler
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

def custom_svr_rbf_kernel(X, Y):
    return my_rbf_kernel(X, Y, length_scale=1.5)

# 数据加载
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/ARGO_US.xlsx')

# 划分训练集和测试集
total_samples = len(data)
split_index = int(0.8 * total_samples)
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]

# 分离特征和目标变量
X_train = train_data.iloc[:, 1:]
y_train = train_data.iloc[:, 0]
X_test = test_data.iloc[:, 1:]
y_test = test_data.iloc[:, 0]

# 标准化处理
scaler = StandardScaler()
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
    'gamma': [0.001],
    'epsilon': [0.01],
    'tol': [0.1],
    'kernel': [custom_svr_rbf_kernel]
}

# 使用 GridSearchCV 进行参数调优
svr = SVR()
grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

# 输出最佳参数
print(f"Best parameters: {grid_search.best_params_}")

# 使用最佳参数进行预测
best_svr = grid_search.best_estimator_
y_pred_best = best_svr.predict(X_test_scaled)

# 计算最佳模型的评估指标
r2_best, rmse_best, mae_best = evaluate_model(y_test, y_pred_best)

print(f"Best RBF Kernel R^2: {r2_best:.2f}, RMSE: {rmse_best:.2f}, MAE: {mae_best:.2f}")

# 保存模型和标准化对象
dump(best_svr, 'best_svr_custom_US1.joblib')
dump(scaler, 'scaler_svm_US1.joblib')

# 可视化真实值与预测值的对比
plt.figure(figsize=(18, 5))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Best Custom RBF Kernel')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.tight_layout()
plt.show()

# 使用SHAP进行解释
explainer = shap.KernelExplainer(best_svr.predict, X_train_scaled)
shap_values = explainer.shap_values(X_test_scaled)

# 可视化SHAP值
shap.summary_plot(shap_values, X_test_scaled, feature_names=X_test.columns)
