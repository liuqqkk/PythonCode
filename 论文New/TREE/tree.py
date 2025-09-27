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
df = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/ARGO.xlsx')

# 分离特征和目标变量
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# 选择第一到第七列进行标准化
X_to_standardize = X.iloc[:, :7]
X_not_to_standardize = X.iloc[:, 7:]

# 创建标准化器
scaler = StandardScaler()

# 对选定的列进行标准化
X_std = scaler.fit_transform(X_to_standardize)

# 将标准化后的数据与未标准化的数据合并
X_processed = np.hstack((X_std, X_not_to_standardize))

# 获取总样本数并计算分界点索引
total_samples = len(df)
split_index = int(0.8 * total_samples)

# 手动划分训练集和测试集
X_train = X_processed[:split_index]
y_train = y[:split_index]
X_test = X_processed[split_index:]
y_test = y[split_index:]

# 使用决策树回归器拟合模型
regr = DecisionTreeRegressor(max_depth=10, random_state=0)
regr.fit(X_train, y_train)

# 在训练集上进行预测
y_pred_train = regr.predict(X_train)

# 计算训练集的评估指标
r2_train = r2_score(y_train, y_pred_train)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)
print(f"训练集 R²: {r2_train:.2f}, RMSE: {rmse_train:.2f}, MAE: {mae_train:.2f}")

# 在测试集上进行预测
y_pred_test = regr.predict(X_test)

# 计算测试集的评估指标
r2_test = r2_score(y_test, y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)
print(f"测试集 R²: {r2_test:.2f}, RMSE: {rmse_test:.2f}, MAE: {mae_test:.2f}")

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
dump(regr, 'tree.joblib')
print("模型保存成功。")
dump(scaler, 'scaler_tree.joblib')
print("标准化对象保存成功。")
