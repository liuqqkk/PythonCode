import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from joblib import dump

# Load sample data
file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx'  # 确保这里的路径是你文件的实际路径
data = pd.read_excel(file_path)

# Split data into features and target
X = data.iloc[:, 1:]  # 使用文件中除第一列之外的所有列作为输入特征
y = data.iloc[:, 0]  # 使用文件中的第一列作为目标变量

# 划分训练集、验证集和测试集
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)  # 先分割出40%作为临时数据集
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)  # 将临时数据集一分为二

# 标准化处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 训练集标准化
X_val_scaled = scaler.transform(X_val)          # 验证集标准化，使用训练集的参数
X_test_scaled = scaler.transform(X_test)        # 测试集标准化，使用训练集的参数

# Fit regression models
svr_rbf = SVR(kernel="rbf", C=100, gamma='auto', epsilon=0.1)
svr_lin = SVR(kernel="linear", C=100, gamma='auto')
svr_poly = SVR(kernel="poly", C=100, gamma='auto', degree=3, epsilon=0.1, coef0=1)

# Train models on the training data
svr_rbf.fit(X_train_scaled, y_train)
svr_lin.fit(X_train_scaled, y_train)
svr_poly.fit(X_train_scaled, y_train)

# Evaluate models on the test data
y_pred_rbf = svr_rbf.predict(X_test_scaled)
y_pred_lin = svr_lin.predict(X_test_scaled)
y_pred_poly = svr_poly.predict(X_test_scaled)

print(f"RBF Kernel R^2: {r2_score(y_test, y_pred_rbf):.2f}")
print(f"Linear Kernel R^2: {r2_score(y_test, y_pred_lin):.2f}")
print(f"Polynomial Kernel R^2: {r2_score(y_test, y_pred_poly):.2f}")

# Save models and scaler
#dump(svr_rbf, 'svr_rbf.joblib')
#dump(svr_lin, 'svr_lin.joblib')
#dump(svr_poly, 'svr_poly.joblib')
#dump(scaler, 'scaler_svm.joblib')

print("模型和标准化对象保存成功。")
