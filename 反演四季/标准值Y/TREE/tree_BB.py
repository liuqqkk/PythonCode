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
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\BBY\TREE_BB_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化所有数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 对所有数据进行标准化

# 使用决策树回归器拟合模型
regr = DecisionTreeRegressor(max_depth=10, random_state=0)
regr.fit(X_std, y)

# 进行反演预测
y_pred = regr.predict(X_std)

# 计算评估指标
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
print(f"反演结果 R²: {r2:.3f}, RMSE: {rmse:.3f}, MAE: {mae:.3f}")

# 绘制真实值与预测值的散点图
plt.figure(figsize=(10, 5))
plt.scatter(range(len(y)), y, color='blue', label='真实值', alpha=0.5)
plt.scatter(range(len(y_pred)), y_pred, color='red', label='预测值', alpha=0.5)

plt.title('决策树回归反演预测结果')
plt.xlabel('样本索引')
plt.ylabel('目标变量值')
plt.legend()
plt.show()

# 保存模型和标准化对象
dump(regr, 'tree_BB.joblib')
print("模型保存成功。")
dump(scaler, 'scaler_tree_BB.joblib')
print("标准化对象保存成功。")

# 保存反演结果
inversion_results = pd.DataFrame({
    'DOH': y,
    'TREE': y_pred
})
inversion_results.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\BBYP\TREE_BB_YP.xlsx', index=False)
print("反演结果已保存到 TREE_BB_XP.xlsx")
