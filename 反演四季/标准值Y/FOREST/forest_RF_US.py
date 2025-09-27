import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from joblib import dump, load

# 加载数据
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USY\RF_US_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 所有数据进行标准化

# 初始化模型和交叉验证分割器
model = RandomForestRegressor(min_samples_leaf=5, random_state=0)
param_grid = {"n_estimators": [10, 20, 50, 100]}
cv = KFold(n_splits=6, shuffle=True, random_state=0)

# 执行模型训练和评估
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=cv, n_jobs=-1, return_train_score=True)
grid_search.fit(X_std, y)  # 使用标准化后的数据进行训练

# 保存网格搜索得到的最佳模型
dump(grid_search.best_estimator_, 'random_forest_best_US.joblib')
print("random_forest_best_US.joblib 保存成功。")

# 使用训练数据预测并计算评估指标
y_pred = grid_search.best_estimator_.predict(X_std)
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = mean_absolute_error(y, y_pred)
print(f"Random Forest 模型评估：R² = {r2:.3f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}")

# 保存标准化器
dump(scaler, 'scaler_RF_US.joblib')
print("scaler_RF_US.joblib 保存成功。")

# 加载新数据并执行反演预测
data_new = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USY\RF_US_Y.xlsx')
X_new = data_new.iloc[:, 1:]  # 所有行，除了第一列的数据
y_new = data_new.iloc[:, 0]  # 第一列的数据

# 使用保存的标准化器对新数据进行标准化
scaler_new = load('scaler_RF_US.joblib')
X_std_new = scaler_new.transform(X_new)

# 加载最佳模型
best_model = load('random_forest_best_US.joblib')

# 使用模型进行反演预测
y_inversion = best_model.predict(X_std_new)

# 将反演结果保存到 DataFrame
inversion_results = pd.DataFrame({
    'DOH': y,
    'RF': y_inversion,
})

# 将结果保存为 Excel 文件
inversion_results.to_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USYP\RF_US_YP.xlsx', index=False)
print("反演结果已保存到 RF_US_YP.xlsx")
