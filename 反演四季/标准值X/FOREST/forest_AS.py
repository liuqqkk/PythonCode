import pandas as pd
import numpy as np
import plotly.colors as colors
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from joblib import dump

# 加载数据
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\ARGO_AS_X.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 所有数据进行标准化

# 初始化模型和交叉验证分割器
models = {
    "Random Forest": RandomForestRegressor(min_samples_leaf=5, random_state=0),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(max_leaf_nodes=15, random_state=0, early_stopping=False),
}
param_grids = {
    "Random Forest": {"n_estimators": [10, 20, 50, 100]},
    "Hist Gradient Boosting": {"max_iter": [10, 20, 50, 100, 300, 500]},
}
cv = KFold(n_splits=6, shuffle=True, random_state=0)

# 执行模型训练和评估
results = []
for name, model in models.items():
    grid_search = GridSearchCV(estimator=model, param_grid=param_grids[name], cv=cv, n_jobs=-1, return_train_score=True)
    grid_search.fit(X_std, y)  # 使用标准化后的数据进行训练

    # 保存网格搜索得到的最佳模型
    model_name = name.replace(" ", "_").lower()
    dump(grid_search.best_estimator_, f'{model_name}_best_AS.joblib')
    print(f"{model_name}_best_AS.joblib 保存成功。")

    # 使用训练数据预测并计算评估指标
    y_pred = grid_search.best_estimator_.predict(X_std)
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    print(f"{name} 模型评估：R² = {r2:.3f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}")

    result = {
        "model": name,
        "cv_results": pd.DataFrame(grid_search.cv_results_),
        "r2": r2,
        "rmse": rmse,
        "mae": mae
    }
    results.append(result)  # 将结果存储到results列表中

# 保存标准化器
dump(scaler, 'scaler_AS.joblib')
print("标准化器保存成功。")

# 导入所需的库
import pandas as pd
import numpy as np
from joblib import load

# 加载数据
data_new = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\ARGO_AS_X.xlsx')

# 分离特征和目标变量
X_new = data_new.iloc[:, 1:]  # 所有行，除了第一列的数据
y_new = data_new.iloc[:, 0]  # 第一列的数据

# 加载标准化器
scaler_new = load('scaler_AS.joblib')
X_std_new = scaler_new.transform(X)  # 使用保存的标准化器对新数据进行标准化

# 加载最佳模型
best_rf_model = load('random_forest_best_AS.joblib')  # 随机森林模型
best_hgb_model = load('hist_gradient_boosting_best_AS.joblib')  # 直方图梯度提升模型

# 使用模型进行反演预测
y_inversion_rf = best_rf_model.predict(X_std)  # 使用随机森林进行反演预测
y_inversion_hgb = best_hgb_model.predict(X_std)  # 使用梯度提升进行反演预测

# 将反演结果保存到 DataFrame
inversion_results_RF = pd.DataFrame({
    'DOH': y,
    'RF': y_inversion_rf,
})

inversion_results_HGB = pd.DataFrame({
    'DOH': y,
    'HGB': y_inversion_hgb
})

# 将结果保存为 Excel 文件
inversion_results_RF.to_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASXP\RF_AS_XP.xlsx', index=False)
inversion_results_HGB.to_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASXP\HGB_AS_XP.xlsx', index=False)
print("反演结果已保存到 ARGO_AS_XP.xlsx")

