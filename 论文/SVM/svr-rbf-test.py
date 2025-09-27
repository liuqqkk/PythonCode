from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd

# 加载数据
file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx'
data = pd.read_excel(file_path)
X = data.iloc[:, 1:]  # 输入特征
y = data.iloc[:, 0]   # 目标变量

# 创建SVR模型
svr = SVR(kernel="rbf")

# 创建pipeline，包括标准化处理
pipeline = make_pipeline(StandardScaler(), svr)

# 参数范围
param_grid = {
    'svr__C': [0.1, 1, 10, 100],
    'svr__gamma': [0.001, 0.01, 0.1, 1],
    'svr__epsilon': [0.01, 0.1, 1]
}

# 创建GridSearchCV对象
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2')

# 拟合数据
grid_search.fit(X, y)

# 打印最佳参数
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search.best_score_))
