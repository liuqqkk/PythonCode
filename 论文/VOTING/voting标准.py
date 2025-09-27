import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
from joblib import dump

from sklearn.datasets import load_diabetes
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 加载糖尿病数据集
#X, y = load_diabetes(return_X_y=True)

df = pd.read_excel('NO_EPV.xlsx', engine='openpyxl')

# 分离特征和目标变量
X = df.iloc[:, 1:]  # 所有行，除了第一列的数据
y = df.iloc[:, 0]  # 第一列的数据

# 选择第一到六列进行标准化
X_to_standardize = X.iloc[:, :7]  # 选择要标准化的列
X_not_to_standardize = X.iloc[:, 7:]  # 选择不标准化的列

# 创建标准化器
scaler = StandardScaler()

# 对选定的列进行标准化
X_std = scaler.fit_transform(X_to_standardize)

# 将标准化后的数据与未标准化的数据合并
X_processed = np.hstack((X_std, X_not_to_standardize))

# 初始化三个回归器
reg1 = GradientBoostingRegressor(random_state=1)
reg2 = RandomForestRegressor(random_state=1)
reg3 = LinearRegression()

'''# 训练三个回归器
reg1.fit(X, y)
reg2.fit(X, y)
reg3.fit(X, y)'''

# 训练三个回归器
reg1.fit(X_processed, y)
reg2.fit(X_processed, y)
reg3.fit(X_processed, y)

# 使用三个回归器构建投票回归器
ereg = VotingRegressor([("gb", reg1), ("rf", reg2), ("lr", reg3)])
#ereg.fit(X, y)
ereg.fit(X_processed, y)

'''# 对前20个样本进行预测
xt = X[:]
pred1 = reg1.predict(xt)
pred2 = reg2.predict(xt)
pred3 = reg3.predict(xt)
pred4 = ereg.predict(xt)'''

# 对前20个样本进行预测
xt = X_processed[:]
pred1 = reg1.predict(xt)
pred2 = reg2.predict(xt)
pred3 = reg3.predict(xt)
pred4 = ereg.predict(xt)

# 对整个数据集进行预测并计算R^2值
y_pred = ereg.predict(X_processed)
r2 = r2_score(y, y_pred)

# 绘图展示前20个样本的预测结果
plt.figure()
plt.plot(pred1, "gd", label="GradientBoostingRegressor")
plt.plot(pred2, "b^", label="RandomForestRegressor")
plt.plot(pred3, "ys", label="LinearRegression")
plt.plot(pred4, "r*", ms=10, label="VotingRegressor")

plt.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
plt.ylabel("predicted")
plt.xlabel("training samples")
plt.legend(loc="best")
plt.title("Regressor predictions and their average")

# 打印R^2值
print("R^2值:", r2)

plt.show()

#dump(GradientBoostingRegressor, 'GBR.joblib')
#dump(RandomForestRegressor, 'RFR.joblib')
dump(ereg, 'voting.joblib')

print("模型保存成功。")

dump(scaler, 'scaler_voting.joblib')

print("标准化对象保存成功。")