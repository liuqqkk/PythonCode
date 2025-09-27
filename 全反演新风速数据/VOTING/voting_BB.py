import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
from joblib import dump
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/全反演新风速数据/ARGO_BB.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 对所有数据进行标准化

# 初始化三个回归器
reg1 = GradientBoostingRegressor(random_state=1)
reg2 = RandomForestRegressor(random_state=1)
reg3 = LinearRegression()

# 使用三个回归器构建投票回归器
ereg = VotingRegressor([("gb", reg1), ("rf", reg2), ("lr", reg3)])
ereg.fit(X_std, y)  # 在所有数据上训练投票回归器

# 在所有数据上进行预测并计算评估指标
y_pred = ereg.predict(X_std)
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
print(f"R^2: {r2:.3f}, RMSE: {rmse:.3f}, MAE: {mae:.3f}")

# 绘图展示所有样本的真实值与预测值对比
plt.figure(figsize=(12, 6))
plt.scatter(range(len(y)), y, color='blue', label='True values', alpha=0.5)
plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted values', alpha=0.5)

plt.ylabel("Value")
plt.xlabel("Samples")
plt.legend(loc="best")
plt.title("Regressor predictions (all samples)")

plt.show()

# 保存模型和标准化器
dump(ereg, 'voting_BB.joblib')
print("模型保存成功。")

dump(scaler, 'scaler_voting_BB.joblib')
print("标准化对象保存成功。")