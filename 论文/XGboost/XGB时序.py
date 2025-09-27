import pandas as pd#用于数据操作和处理。
import xgboost as xgb#用于构建和训练 XGBoost 模型。
from xgboost import plot_importance#用于绘制特征重要性图。
import matplotlib.pyplot as plt#用于数据可视化。
from sklearn.metrics import mean_squared_error, r2_score#用于计算模型性能指标。
from joblib import dump#用于保存训练好的模型。
import time

# 导入数据集
data = pd.read_csv('D:\PyCharm 2023.3.4\代码\pythonProject\.venv\代码\论文\XGboost\data3.csv')
#从指定路径读取数据集文件，生成一个 DataFrame 对象。

##分割数据集
#获取总样本数并计算分界点索引
total_samples = len(data)
split_index = int(0.7 * total_samples)
# 手动划分训练集和测试集
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]
#计算总样本数，并按 70% 划分训练集和测试集。

# 分离特征和目标
X_train = train_data.iloc[:, 1:]
y_train = train_data.iloc[:, 0]
X_test = test_data.iloc[:, 1:]
y_test = test_data.iloc[:, 0]
#分离特征（X）和目标变量（y）。假设第一列是目标变量，其余列是特征。

# 初始化模型
model = xgb.XGBRegressor(#
    max_depth=5,  # 树的最大深度
    learning_rate=0.1,  # 学习率
    n_estimators=1000,  # 树的数量
    objective='reg:squarederror',  # 目标函数为平方误差。
    booster='gbtree',  # 选择使用基于树的模型
    gamma=0,  # 分裂叶节点所需的最小损失减少
    min_child_weight=1,  # 叶子节点最小样本数
    subsample=0.5,  # 随机采样比例
    colsample_bytree=1,  # 特征采样比例（每棵树使用的特征数量比例。）
    reg_alpha=1,  # L1 正则项
    reg_lambda=1,  # L2 正则项
    random_state=0  # 随机种子
)

# 记录开始时间
start_time = time.time()

# 训练模型，移除 eval_metric
model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=50, early_stopping_rounds=200)
#使用训练数据训练模型，并在训练过程中评估验证集的性能。
#eval_set 设置评估数据集。
#verbose 控制日志输出频率。
#early_stopping_rounds 设置早停条件，如果验证集性能在指定轮数内没有提升，则提前停止训练。

# 记录结束时间
end_time = time.time()

# 计算训练时间
training_time = end_time - start_time

print('Training time:', training_time, 'seconds')
# 保存模型
#dump(model, 'xgboost.joblib')#

# 对测试集进行预测
predictions = model.predict(X_test)
#使用测试数据进行预测。

# 计算 MSE 和 R^2
mse = mean_squared_error(y_test, predictions)#均方误差。
r2 = r2_score(y_test, predictions)#R²（判定系数）。
rmse = mean_squared_error(y_test, predictions, squared=False)#均方根误差。

print('MSE:', mse)
print('R^2:', r2)
print('RMSE:', rmse)

# 显示重要特征
plot_importance(model)
plt.show()
#绘制并显示特征重要性图，以便了解哪些特征对模型的贡献最大。

# 绘制实际值与预测值的对比图
plt.figure(figsize=(10, 5))
plt.plot(y_test.reset_index(drop=True), label='Actual')
plt.plot(predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()
#绘制实际值和预测值的对比图，直观展示模型的预测效果。
