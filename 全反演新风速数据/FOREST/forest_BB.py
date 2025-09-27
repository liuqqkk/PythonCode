import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from joblib import dump

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/全反演新风速数据/ARGO_BB.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化数据
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 对所有数据进行标准化

# 初始化模型和交叉验证分割器
models = {
    "Random Forest": RandomForestRegressor(min_samples_leaf=5, random_state=0),
}
param_grids = {
    "Random Forest": {"n_estimators": [10, 20, 50, 100]},
}
cv = KFold(n_splits=6, shuffle=True, random_state=0)

# 执行模型训练
for name, model in models.items():
    grid_search = GridSearchCV(estimator=model, param_grid=param_grids[name], cv=cv, n_jobs=-1, return_train_score=True)
    grid_search.fit(X_std, y)  # 使用标准化后的数据进行训练

    # 保存网格搜索得到的最佳模型
    model_name = name.replace(" ", "_").lower()
    dump(grid_search.best_estimator_, f'{model_name}_best_BB.joblib')
    print(f"{model_name}_best_BB.joblib 保存成功。")

# 保存标准化器
dump(scaler, 'scaler_BB.joblib')
print("标准化器保存成功。")