import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
from joblib import dump
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

# 自定义高斯核函数1（RBF）
def my_rbf_kernel1(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    K = np.exp(-dists / (2 * length_scale ** 2))
    return K

# 自定义组合核函数
def combined_kernel1(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel1(X, Y, length_scale=1.5)
    return 0.3*linear_kernel + 0.7*rbf_kernel

# 自定义高斯核函数（RBF）
def my_rbf_kernel2(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    K = np.exp(-dists / (2 * length_scale ** 2))
    return K

# 自定义组合核函数
def combined_kernel2(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel2(X, Y, length_scale=1.5)
    return 0.4*linear_kernel + 0.6*rbf_kernel

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.8 * total_samples)

X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化训练数据和测试数据
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# 初始化自定义SVR使用自定义内核
svr_custom1 = SVR(kernel=combined_kernel1)  # 使用自定义的组合核函数
svr_custom1.fit(X_train_std, y_train)

svr_custom2 = SVR(kernel=combined_kernel2)  # 使用自定义的组合核函数
svr_custom2.fit(X_train_std, y_train)

# 初始化其他回归器
reg1 = GradientBoostingRegressor(random_state=1)
reg2 = RandomForestRegressor(random_state=1)
reg3 = XGBRegressor(random_state=1)

# 训练三个回归器
reg1.fit(X_train_std, y_train)
reg2.fit(X_train_std, y_train)
reg3.fit(X_train_std, y_train)

# 使用三个回归器构建投票回归器，将自定义SVR加入其中
ereg = VotingRegressor([("gb", reg1), ("rf", reg2), ("xgb", reg3), ("svr1", svr_custom1)])

# 训练VotingRegressor
ereg.fit(X_train_std, y_train)

# 在训练集上进行预测并计算评估指标
y_train_pred = ereg.predict(X_train_std)
r2_train = r2_score(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
mae_train = mean_absolute_error(y_train, y_train_pred)
print(f"训练集 R^2: {r2_train:.3f}, RMSE: {rmse_train:.3f}, MAE: {mae_train:.3f}")

# 在测试集上进行预测并计算评估指标
y_test_pred = ereg.predict(X_test_std)
r2_test = r2_score(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae_test = mean_absolute_error(y_test, y_test_pred)
print(f"测试集 R^2: {r2_test:.3f}, RMSE: {rmse_test:.3f}, MAE: {mae_test:.3f}")

# 绘图展示测试集所有样本的真实值与预测值对比
plt.figure(figsize=(12, 6))
plt.scatter(range(len(y_test)), y_test, color='blue', label='True values', alpha=0.5)
plt.scatter(range(len(y_test_pred)), y_test_pred, color='red', label='Predicted values', alpha=0.5)

plt.ylabel("Value")
plt.xlabel("Samples")
plt.legend(loc="best")
plt.title("Regressor predictions (all test samples)")

plt.show()

# 保存模型和标准化器
dump(ereg, 'voting_US_with_custom_kernel.joblib')
print("模型保存成功。")

dump(scaler, 'scaler_voting_US_with_custom_kernel.joblib')
print("标准化对象保存成功。")