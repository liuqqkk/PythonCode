import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
import plotly.colors as colors
import plotly.express as px
from plotly.subplots import make_subplots
from joblib import dump

# 加载Excel文件
file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx'  # 修改为你的文件路径
data = pd.read_excel(file_path)

# 分离特征和目标变量
X = data.iloc[:, 1:]
y = data.iloc[:, 0]

# 选择第一到六列进行标准化
X_to_standardize = X.iloc[:, :7]  # 选择要标准化的列
X_not_to_standardize = X.iloc[:, 7:]  # 选择不标准化的列

# 创建标准化器
scaler = StandardScaler()

# 对选定的列进行标准化
X_std = scaler.fit_transform(X_to_standardize)

# 将标准化后的数据与未标准化的数据合并
X_processed = np.hstack((X_std, X_not_to_standardize))

# 获取物理CPU核心数
N_CORES = joblib.cpu_count(only_physical_cores=True)

# 初始化模型字典
models = {
    "Random Forest": RandomForestRegressor(min_samples_leaf=5, random_state=0, n_jobs=N_CORES),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(max_leaf_nodes=15, random_state=0, early_stopping=False),
}

# 初始化参数网格字典
param_grids = {
    "Random Forest": {"n_estimators": [10, 20, 50, 100]},
    "Hist Gradient Boosting": {"max_iter": [10, 20, 50, 100, 300, 500]},
}

# 初始化交叉验证分割器
cv = KFold(n_splits=6, shuffle=True, random_state=0)

# 执行模型训练和评估
results = []
for name, model in models.items():
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        return_train_score=True,
        cv=cv,
    ).fit(X, y)

    # 保存网格搜索得到的最佳模型
    model_name = name.replace(" ", "_").lower()
    dump(grid_search.best_estimator_, f'{model_name}_best.joblib')
    print(f"{model_name}_best.joblib 保存成功。")

    result = {"model": name, "cv_results": pd.DataFrame(grid_search.cv_results_)}
    results.append(result)

# 保存归一化对象
dump(scaler, 'scaler_forest.joblib')
print("标准化对象保存成功。")

# 可视化
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=["Train time vs score", "Predict time vs score"],  # 子图标题
)
model_names = [result["model"] for result in results]  # 获取模型名称列表
colors_list = colors.qualitative.Plotly * (
    len(model_names) // len(colors.qualitative.Plotly) + 1  # 生成足够的颜色列表
)

for idx, result in enumerate(results):
    cv_results = result["cv_results"].round(3)  # 获取交叉验证结果，并四舍五入
    model_name = result["model"]
    param_name = list(param_grids[model_name].keys())[0]  # 获取参数名称
    cv_results[param_name] = cv_results["param_" + param_name]  # 将参数值加入结果中
    cv_results["model"] = model_name  # 加入模型名称

    # 添加散点图和折线图到训练时间和分数关系图
    scatter_fig = px.scatter(
        cv_results,
        x="mean_fit_time",
        y="mean_test_score",
        error_x="std_fit_time",
        error_y="std_test_score",
        hover_data=param_name,
        color="model",
    )
    line_fig = px.line(
        cv_results,
        x="mean_fit_time",
        y="mean_test_score",
    )

    # 修改颜色并将图形添加到主图
    scatter_trace = scatter_fig["data"][0]
    line_trace = line_fig["data"][0]
    scatter_trace.update(marker=dict(color=colors_list[idx]))
    line_trace.update(line=dict(color=colors_list[idx]))
    fig.add_trace(scatter_trace, row=1, col=1)
    fig.add_trace(line_trace, row=1, col=1)

    # 添加散点图和折线图到预测时间和分数关系图，操作与上面相同
    scatter_fig = px.scatter(
        cv_results,
        x="mean_score_time",
        y="mean_test_score",
        error_x="std_score_time",
        error_y="std_test_score",
        hover_data=param_name,
    )
    line_fig = px.line(
        cv_results,
        x="mean_score_time",
        y="mean_test_score",
    )

    scatter_trace = scatter_fig["data"][0]
    line_trace = line_fig["data"][0]
    scatter_trace.update(marker=dict(color=colors_list[idx]))
    line_trace.update(line=dict(color=colors_list[idx]))
    fig.add_trace(scatter_trace, row=1, col=2)
    fig.add_trace(line_trace, row=1, col=2)

# 更新图形布局
fig.update_layout(
    xaxis=dict(title="Train time (s) - lower is better"),
    yaxis=dict(title="Test R2 score - higher is better"),
    xaxis2=dict(title="Predict time (s) - lower is better"),
    legend=dict(x=0.72, y=0.05, traceorder="normal", borderwidth=1),
    title=dict(x=0.5, text="Speed-score trade-off of tree-based ensembles"),
)
fig.show()  # 展示图形