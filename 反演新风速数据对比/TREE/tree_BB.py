import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from joblib import dump

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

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

# 标准化训练数据和测试数据
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)  # 训练集进行fit和transform
X_test_std = scaler.transform(X_test)  # 测试集仅进行transform

# 使用决策树回归器拟合模型
regr = DecisionTreeRegressor(max_depth=10, random_state=0)
regr.fit(X_train_std, y_train)

# 在训练集上进行预测
y_pred_train = regr.predict(X_train_std)

# 计算训练集的评估指标
r2_train = r2_score(y_train, y_pred_train)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)
print(f"训练集 R²: {r2_train:.3f}, RMSE: {rmse_train:.3f}, MAE: {mae_train:.3f}")

# 在测试集上进行预测
y_pred_test = regr.predict(X_test_std)

# 计算测试集的评估指标
r2_test = r2_score(y_test, y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)
print(f"测试集 R²: {r2_test:.3f}, RMSE: {rmse_test:.3f}, MAE: {mae_test:.3f}")

# 绘制训练集和测试集真实值与预测值的散点图
plt.figure(figsize=(12, 6))

plt.scatter(range(len(y_train)), y_train, color='blue', label='训练集真实值', alpha=0.5)
plt.scatter(range(len(y_pred_train)), y_pred_train, color='red', label='训练集预测值', alpha=0.5)
plt.scatter(range(len(y_test)), y_test, color='green', label='测试集真实值', alpha=0.5)
plt.scatter(range(len(y_pred_test)), y_pred_test, color='orange', label='测试集预测值', alpha=0.5)

plt.title('决策树回归训练集和测试集预测结果')
plt.xlabel('样本索引')
plt.ylabel('目标变量值')
plt.legend()
plt.show()

# 保存模型和标准化器
dump(regr, 'tree_BB_ALL_特别.joblib')
print("模型保存成功。")
dump(scaler, 'scaler_tree_BB_ALL_特别.joblib')
print("标准化对象保存成功。")
