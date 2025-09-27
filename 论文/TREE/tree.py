import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载Excel文件
df = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx', engine='openpyxl')

# 分离特征和目标变量
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# 选择第一到六列进行标准化
X_to_standardize = X.iloc[:, :7]
X_not_to_standardize = X.iloc[:, 7:]

# 创建标准化器
scaler = StandardScaler()

# 对选定的列进行标准化
X_std = scaler.fit_transform(X_to_standardize)

# 将标准化后的数据与未标准化的数据合并
X_processed = np.hstack((X_std, X_not_to_standardize))

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# 使用决策树回归器拟合模型
regr = DecisionTreeRegressor(max_depth=20, random_state=0)
regr.fit(X_train, y_train)

# 在训练集上进行预测
y_pred_train = regr.predict(X_train)

# 计算训练集的R^2值
r2_train = r2_score(y_train, y_pred_train)
print("训练集R^2值:", r2_train)

# 在测试集上进行预测
y_pred_test = regr.predict(X_test)

# 计算测试集的R^2值
r2_test = r2_score(y_test, y_pred_test)
print("测试集R^2值:", r2_test)

# 绘制训练集和测试集真实值与预测值的散点图
plt.scatter(range(len(y_train)), y_train, color='blue', label='训练集真实值', alpha=0.5)
plt.scatter(range(len(y_pred_train)), y_pred_train, color='red', label='训练集预测值', alpha=0.5)
plt.scatter(range(len(y_test)), y_test, color='green', label='测试集真实值', alpha=0.5)
plt.scatter(range(len(y_pred_test)), y_pred_test, color='orange', label='测试集预测值', alpha=0.5)
plt.title('决策树回归训练集和测试集预测结果')
plt.xlabel('样本索引')
plt.ylabel('目标变量值')
plt.legend()
plt.show()

dump(regr, 'tree1.joblib')

print("模型保存成功。")

dump(scaler, 'scaler_tree1.joblib')

print("标准化对象保存成功。")