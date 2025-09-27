import pandas as pd
import xgboost as xgb
from xgboost import plot_importance
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score  # 导入 r2_score
from joblib import dump

# 导入数据集
data = pd.read_csv('NO_EPV.csv')  # 确保替换为您数据的实际路径
X = data.iloc[:, 1:]  # 第一列是目标变量，其余是特征
y = data.iloc[:, 0]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = xgb.XGBRegressor(
    max_depth=4,# 每一棵树最大深度，默认6；
    learning_rate=0.8, # 学习率，每棵树的预测结果都要乘以这个学习率，默认0.3；
    n_estimators=1000,# 使用多少棵树来拟合，也可以理解为多少次迭代。默认100；
    objective='reg:squarederror',
    booster='gbtree',# 有两种模型可以选择gbtree和gblinear。gbtree使用基于树的模
    gamma=0,# 叶节点上进行进一步分裂所需的最小"损失减少"。默认0；
    min_child_weight=1, # 可以理解为叶子节点最小样本数，默认1；
    subsample=0.5, # 可以理解为叶子节点最小样本数，默认1；取值范围(0, 1]
    colsample_bytree=1,  # 每次拟合一棵树之前，决定使用多少个特征，参数默认1，取值范围(0, 1]。
    reg_alpha=1,# 默认为0，控制模型复杂程度的权重值的 L1 正则项参数，参数值越大，模型越不容易过拟合。
    reg_lambda=1, # 默认为1，控制模型复杂度的权重值的L2正则化项参数，参数越大，模型越不容易过拟合。
    random_state=0 # 随机种子
)

# 训练模型，移除 eval_metric
model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=50, early_stopping_rounds=20)

#(model, 'xgboost.joblib')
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

plt.figure(figsize=(10, 5))
plt.plot(y_test.reset_index(drop=True), label='Actual')
plt.plot(predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()