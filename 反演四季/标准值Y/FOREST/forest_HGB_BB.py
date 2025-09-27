import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from joblib import dump, load

# 加载数据
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\BBY\RF_BB_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 所有数据进行标准化

# 初始化模型和交叉验证分割器
model = HistGradientBoostingRegressor(max_leaf_nodes=15, random_state=0)
param_grid = {"max_iter": [10, 20, 50, 100, 300, 500]}
cv = KFold(n_splits=6, shuffle=True, random_state=0)

# 执行模型训练和评估
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=cv, n_jobs=-1, return_train_score=True)
grid_search.fit(X_std, y)  # 使用标准化后的数据进行训练

# 保存网格搜索得到的最佳模型
dump(grid_search.best_estimator_, 'hist_gradient_boosting_best_BB.joblib')
print("hist_gradient_boosting_best_BB.joblib 保存成功。")

# 使用训练数据预测并计算评估指标
y_pred = grid_search.best_estimator_.predict(X_std)
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
print(f"Hist Gradient Boosting 模型评估：R² = {r2:.3f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}")

# 保存标准化器
dump(scaler, 'scaler_HGB_BB.joblib')
print("scaler_HGB_BB.joblib 保存成功。")

# 加载新数据并执行反演预测
data_new = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\BBY\RF_BB_Y.xlsx')
X_new = data_new.iloc[:, 1:]  # 所有行，除了第一列的数据
y_new = data_new.iloc[:, 0]  # 第一列的数据

# 使用保存的标准化器对新数据进行标准化
scaler_new = load('scaler_HGB_BB.joblib')
X_std_new = scaler_new.transform(X_new)

# 加载最佳模型
best_model = load('hist_gradient_boosting_best_BB.joblib')

# 使用模型进行反演预测
y_inversion = best_model.predict(X_std_new)

# 将反演结果保存到 DataFrame
inversion_results = pd.DataFrame({
    'DOH': y,
    'HGB': y_inversion,
})

# 将结果保存为 Excel 文件
inversion_results.to_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\BBYP\HGB_BB_YP.xlsx', index=False)
print("反演结果已保存到 HGB_BB_YP.xlsx")
