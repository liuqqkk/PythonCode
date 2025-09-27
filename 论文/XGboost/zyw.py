import pandas as pd
import xgboost as xgb
from xgboost import plot_importance
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from joblib import dump

# 导入数据集
data = pd.read_csv('data1.csv')  # 请替换为实际数据路径

# 获取总样本数并计算分界点索引
total_samples = len(data)
split_index = int(0.8 * total_samples)

# 手动划分训练集和测试集
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]

# 分离特征和目标
X_train = train_data.iloc[:, 1:]
y_train = train_data.iloc[:, 0]
X_test = test_data.iloc[:, 1:]
y_test = test_data.iloc[:, 0]

# 初始化模型
model = xgb.XGBRegressor(
    max_depth=4,  # 树的最大深度
    learning_rate=0.2,  # 学习率
    n_estimators=1000,  # 树的数量
    objective='reg:squarederror',  # 目标函数
    booster='gbtree',  # 使用基于树的模型
    gamma=0,  # 分裂叶节点所需的最小损失减少
    min_child_weight=1,  # 叶子节点最小样本数
    subsample=0.5,  # 随机采样比例
    colsample_bytree=1,  # 特征采样比例
    reg_alpha=1,  # L1 正则项
    reg_lambda=1,  # L2 正则项
    random_state=0  # 随机种子
)

# 训练模型，移除 eval_metric
model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=50, early_stopping_rounds=20)

# 保存模型
# dump(model, 'xgboost.joblib')

# 对测试集进行预测
predictions = model.predict(X_test)

# 计算 MSE 和 R^2
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print('MSE:', mse)
print('R^2:', r2)

# 显示重要特征
plot_importance(model)
plt.show()

# 绘制实际值与预测值的对比图
plt.figure(figsize=(10, 5))
plt.plot(y_test.reset_index(drop=True), label='Actual')
plt.plot(predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()

# 向后预测
# 假设我们要预测未来的10个时间点，基于已有特征生成未来特征
# 这里需要对特征进行推断，假设data1.csv中包含时间特征，可以用这些特征推断未来特征

# 示例：生成未来10个时间点的特征，假设时间特征为 'time'
future_steps = 12
last_known_time = data['mouth'].iloc[-1]
future_times = pd.date_range(last_known_time, periods=future_steps + 1, freq='D')[1:]  # 生成未来时间点

# 创建未来特征数据框，假设其他特征保持不变或有规律变化
future_features = pd.DataFrame({
    'mouth': future_times,
    # 根据具体数据集特征进行填充，例如
    # 'feature1': [value1]*future_steps,
    # 'feature2': [value2]*future_steps,
    # ...
})

# 使用训练好的模型进行预测
future_predictions = model.predict(future_features.iloc[:, 1:])  # 排除时间特征列

# 输出未来预测值
print('Future Predictions:', future_predictions)

# 可视化未来预测值
plt.figure(figsize=(10, 5))
plt.plot(range(len(y_test), len(y_test) + future_steps), future_predictions, label='Future Predictions', color='red')
plt.title('Future Predictions')
plt.xlabel('Future Time Points')
plt.ylabel('Target Variable')
plt.legend()
plt.show()
