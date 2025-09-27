import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from xgboost import plot_importance
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from joblib import dump

# 导入数据集
data = pd.read_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USY\XGB_US_Y.xlsx')  # 确保替换为您数据的实际路径

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化所有数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 对所有数据进行标准化

# 初始化XGBoost回归模型
model = xgb.XGBRegressor(
    max_depth=5,
    learning_rate=0.03,
    n_estimators=1000,
    objective='reg:squarederror',
    booster='gbtree',
    gamma=0,
    min_child_weight=1,
    subsample=0.5,
    colsample_bytree=1,
    reg_alpha=1,
    reg_lambda=1,
    random_state=0
)

# 训练模型，移除测试集相关内容
model.fit(X_std, y, verbose=50)

# 使用全部数据进行反演预测
predictions = model.predict(X_std)

# 计算 MSE、RMSE、MAE 和 R²
mse = mean_squared_error(y, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y, predictions)
r2 = r2_score(y, predictions)

print('MSE:', mse)
print('RMSE:', rmse)
print('MAE:', mae)
print('R²:', r2)

# 显示重要特征
plot_importance(model)
plt.show()

# 绘制真实值和预测值对比
plt.figure(figsize=(10, 5))
plt.plot(y.reset_index(drop=True), label='Actual')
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

# 保存反演结果
inversion_results = pd.DataFrame({
    'DOH': y,
    'XGB': predictions
})
inversion_results.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USYP\XGB_US_YP.xlsx', index=False)
print("反演结果已保存到 XGB_US_XP.xlsx")
