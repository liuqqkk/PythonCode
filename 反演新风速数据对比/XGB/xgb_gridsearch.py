import pandas as pd
import numpy as np
import xgboost as xgb
from xgboost import plot_importance
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from joblib import dump

# 导入数据集
data = pd.read_csv('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/ARGO.csv')  # 确保替换为您数据的实际路径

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

# 定义模型
model = xgb.XGBRegressor(objective='reg:squarederror', booster='gbtree', random_state=0)

# 定义参数网格
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [500, 1000],
    'gamma': [0, 0.1, 0.2],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.5, 0.7, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_alpha': [0, 0.1, 1],
    'reg_lambda': [0.5, 1, 1.5]
}

# 使用GridSearchCV进行超参数调优
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring='neg_mean_squared_error', cv=3, verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)

# 获取最佳模型
best_model = grid_search.best_estimator_

# 对测试集进行预测
predictions = best_model.predict(X_test)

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
plot_importance(best_model)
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

# 保存模型
#dump(best_model, 'xgboost_best_model.joblib')
#print("模型保存成功。")
