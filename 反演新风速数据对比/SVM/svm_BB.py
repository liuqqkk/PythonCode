import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from joblib import dump

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据对比/ARGO_BB_ALL_特别.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.5 * total_samples)

# 手动划分训练集和测试集
X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 训练集标准化
X_test_scaled = scaler.transform(X_test)        # 测试集标准化，使用训练集的参数

# 拟合回归模型
svr_rbf = SVR(kernel="rbf", C=100, gamma=0.05, epsilon=0.1)
svr_lin = SVR(kernel="linear", C=100, gamma='auto')
svr_poly = SVR(kernel="poly", C=100, gamma='auto', degree=3, epsilon=0.1, coef0=1)

# 在训练数据上训练模型
svr_rbf.fit(X_train_scaled, y_train)
svr_lin.fit(X_train_scaled, y_train)
svr_poly.fit(X_train_scaled, y_train)

# 在测试数据上评估模型
y_pred_rbf = svr_rbf.predict(X_test_scaled)
y_pred_lin = svr_lin.predict(X_test_scaled)
y_pred_poly = svr_poly.predict(X_test_scaled)

# 计算评估指标
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

r2_rbf, rmse_rbf, mae_rbf = evaluate_model(y_test, y_pred_rbf)
r2_lin, rmse_lin, mae_lin = evaluate_model(y_test, y_pred_lin)
r2_poly, rmse_poly, mae_poly = evaluate_model(y_test, y_pred_poly)

print(f"RBF Kernel R^2: {r2_rbf:.3f}, RMSE: {rmse_rbf:.3f}, MAE: {mae_rbf:.3f}")
print(f"Linear Kernel R^2: {r2_lin:.3f}, RMSE: {rmse_lin:.3f}, MAE: {mae_lin:.3f}")
print(f"Polynomial Kernel R^2: {r2_poly:.3f}, RMSE: {rmse_poly:.3f}, MAE: {mae_poly:.3f}")

# 保存模型和标准化对象
dump(svr_rbf, 'svr_rbf_BB_ALL_特别.joblib')
dump(svr_lin, 'svr_lin_BB_ALL_特别.joblib')
dump(svr_poly, 'svr_poly_BB_ALL_特别.joblib')
dump(scaler, 'scaler_svm_BB_ALL_特别.joblib')

print("模型和标准化对象保存成功。")

# 可视化真实值与预测值的对比
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.scatter(y_test, y_pred_rbf, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('RBF Kernel')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)

plt.subplot(1, 3, 2)
plt.scatter(y_test, y_pred_lin, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Linear Kernel')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)

plt.subplot(1, 3, 3)
plt.scatter(y_test, y_pred_poly, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Polynomial Kernel')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)

plt.tight_layout()
plt.show()
