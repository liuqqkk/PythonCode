import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from joblib import dump

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/全反演新风速数据/ARGO_US.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化处理
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 对所有数据进行标准化

# 拟合回归模型
svr_rbf = SVR(kernel="rbf", C=100, gamma=0.05, epsilon=0.1)
svr_lin = SVR(kernel="linear", C=100, gamma='auto')
svr_poly = SVR(kernel="poly", C=100, gamma='auto', degree=3, epsilon=0.1, coef0=1)

# 在全部数据上训练模型
svr_rbf.fit(X_scaled, y)
svr_lin.fit(X_scaled, y)
svr_poly.fit(X_scaled, y)

# 保存模型和标准化对象
dump(svr_rbf, 'svr_rbf_US.joblib')
dump(svr_lin, 'svr_lin_US.joblib')
dump(svr_poly, 'svr_poly_US.joblib')
dump(scaler, 'scaler_svm_US.joblib')

print("模型和标准化对象保存成功。")