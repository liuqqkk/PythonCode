import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
from joblib import dump
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 加载数据
data = pd.read_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USY\VOTING_US_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化所有数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 对所有数据进行标准化

# 初始化三个回归器
reg1 = GradientBoostingRegressor(random_state=1)
reg2 = RandomForestRegressor(random_state=1)
reg3 = LinearRegression()

# 训练三个回归器
reg1.fit(X_std, y)
reg2.fit(X_std, y)
reg3.fit(X_std, y)

# 使用三个回归器构建投票回归器
ereg = VotingRegressor([("gb", reg1), ("rf", reg2), ("lr", reg3)])
ereg.fit(X_std, y)

# 使用全部数据进行反演预测并计算评估指标
y_pred = ereg.predict(X_std)
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
print(f"反演结果 R^2: {r2:.3f}, RMSE: {rmse:.3f}, MAE: {mae:.3f}")

# 绘图展示所有样本的真实值与预测值对比
plt.figure(figsize=(10, 5))
plt.scatter(range(len(y)), y, color='blue', label='真实值', alpha=0.5)
plt.scatter(range(len(y_pred)), y_pred, color='red', label='预测值', alpha=0.5)

plt.ylabel("值")
plt.xlabel("样本索引")
plt.legend(loc="best")
plt.title("投票回归器反演预测结果")
plt.show()

# 保存模型和标准化器
dump(ereg, 'voting_US.joblib')
print("模型保存成功。")

dump(scaler, 'scaler_voting_US.joblib')
print("标准化对象保存成功。")

# 保存反演结果
inversion_results = pd.DataFrame({
    'DOH': y,
    'VOTING': y_pred
})
inversion_results.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USYP\VOTING_US_YP.xlsx', index=False)
print("反演结果已保存到 VOTING_US_XP.xlsx")
