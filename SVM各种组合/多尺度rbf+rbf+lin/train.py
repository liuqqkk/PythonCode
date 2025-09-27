import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from joblib import dump
from sklearn.pipeline import Pipeline

# 自定义多尺度RBF核
class MultiScaleRBFKernel:
    def __init__(self, length_scales=[1.0, 2.0], weights=[0.5, 0.5]):
        self.length_scales = length_scales
        self.weights = weights

    def __call__(self, X, Y):
        if len(X.shape) == 1:
            X = X[:, np.newaxis]
        if len(Y.shape) == 1:
            Y = Y[:, np.newaxis]
        K = np.zeros((X.shape[0], Y.shape[0]))
        for length_scale, weight in zip(self.length_scales, self.weights):
            dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
            K += weight * np.exp(-dists / (2 * length_scale ** 2))
        return K

# 自定义SVR以支持多尺度RBF核
class CustomSVR(BaseEstimator, RegressorMixin):
    def __init__(self, C=1.0, epsilon=0.1, tol=1e-3, length_scale1=1.0, weight1=0.5, length_scale2=2.0, weight2=0.5):
        self.C = C
        self.epsilon = epsilon
        self.tol = tol
        self.length_scale1 = length_scale1
        self.weight1 = weight1
        self.length_scale2 = length_scale2
        self.weight2 = weight2
        self.scaler = StandardScaler()
        self.kernel = MultiScaleRBFKernel(length_scales=[self.length_scale1, self.length_scale2],
                                         weights=[self.weight1, self.weight2])
        self.svr = SVR(C=self.C, epsilon=self.epsilon, tol=self.tol, kernel=self.kernel)

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.svr = SVR(C=self.C, epsilon=self.epsilon, tol=self.tol, kernel=self.kernel)
        self.svr.fit(X_scaled, y)
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.svr.predict(X_scaled)

# 评估函数
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

# 数据加载
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\SVM各种组合\ARGO_US.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:].values  # 所有行，除了第一列的数据
y = data.iloc[:, 0].values   # 第一列的数据

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.8 * total_samples)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# 定义Pipeline
pipeline = Pipeline([
    ('svr', CustomSVR())
])

# 定义参数网格
param_grid = {
    'svr__C': [100, 1000],
    'svr__epsilon': [0.01, 0.1],
    'svr__tol': [1e-3, 1e-4],
    'svr__length_scale1': [0.5, 1.0, 1.5],
    'svr__weight1': [0.3, 0.5, 0.7],
    'svr__length_scale2': [1.0, 1.5, 2.0],
    'svr__weight2': [0.3, 0.5, 0.7],
}

# 使用 GridSearchCV 进行参数调优
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

# 输出最佳参数
print(f"最佳参数: {grid_search.best_params_}")

# 使用最佳参数进行预测
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)

# 计算最佳模型的评估指标
r2_best, rmse_best, mae_best = evaluate_model(y_test, y_pred_best)
print(f"最佳模型 R²: {r2_best:.3f}, RMSE: {rmse_best:.3f}, MAE: {mae_best:.3f}")

# 保存模型
dump(best_model, 'svr_best_model.joblib')

# 可视化真实值与预测值的对比
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.5, color='blue', edgecolor='k')
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('真实值 vs 预测值')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='理想拟合')
plt.legend()
plt.tight_layout()
plt.show()