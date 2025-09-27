import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from xgboost import plot_importance
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from joblib import dump

# 导入数据集
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.xlsx')  # 确保替换为您数据的实际路径

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.8 * total_samples)

# 手动划分训练集和测试集
X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化训练数据和测试数据
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)  # 训练集进行fit和transform
X_test_std = scaler.transform(X_test)  # 测试集仅进行transform

model = xgb.XGBRegressor(
    max_depth=5,  # 每一棵树最大深度，默认6；
    learning_rate=0.03,  # 学习率，每棵树的预测结果都要乘以这个学习率，默认0.3；
    n_estimators=1000,  # 使用多少棵树来拟合，也可以理解为多少次迭代。默认100；
    objective='reg:squarederror',
    booster='gbtree',  # 有两种模型可以选择gbtree和gblinear。gbtree使用基于树的模型
    gamma=0,  # 叶节点上进行进一步分裂所需的最小"损失减少"。默认0；
    min_child_weight=1,  # 可以理解为叶子节点最小样本数，默认1；
    subsample=0.5,  # 可以理解为叶子节点最小样本数，默认1；取值范围(0, 1]
    colsample_bytree=1,  # 每次拟合一棵树之前，决定使用多少个特征，参数默认1，取值范围(0, 1]。
    reg_alpha=1,  # 默认为0，控制模型复杂程度的权重值的 L1 正则项参数，参数值越大，模型越不容易过拟合。
    reg_lambda=1,  # 默认为1，控制模型复杂度的权重值的L2正则化项参数，参数越大，模型越不容易过拟合。
    random_state=0  # 随机种子
)

# 训练模型，移除 eval_metric
model.fit(X_train_std, y_train, eval_set=[(X_train_std, y_train), (X_test_std, y_test)], verbose=50, early_stopping_rounds=20)

# 对测试集进行预测
predictions = model.predict(X_test_std)

# 计算 MSE、RMSE、MAE 和 R²
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print('MSE:', mse)
print('RMSE:', rmse)
print('MAE:', mae)
print('R²:', r2)

# 显示重要特征
plot_importance(model)
plt.show()

# 绘制真实值和预测值对比
plt.figure(figsize=(10, 5))
plt.plot(y_test.reset_index(drop=True), label='Actual')
plt.plot(predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()

# 保存标准化器
dump(scaler, 'scaler_xgboost_US.joblib')
print("标准化器和模型保存成功。")

# 保存模型
dump(model, 'xgboost_US.joblib')
print("模型保存成功。")
