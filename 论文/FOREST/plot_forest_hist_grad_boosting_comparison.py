# 从sklearn.datasets导入fetch_california_housing函数，用于加载加利福尼亚房价数据集
from sklearn.datasets import fetch_california_housing

# 加载数据集，返回特征矩阵X和目标向量y，并指定以DataFrame的形式返回
X, y = fetch_california_housing(return_X_y=True, as_frame=True)
# 获取样本数和特征数
n_samples, n_features = X.shape
# 打印样本数和特征数
print(f"The dataset consists of {n_samples} samples and {n_features} features")

# 导入joblib库用于获取CPU核心数
import joblib

# 获取物理CPU核心数
N_CORES = joblib.cpu_count(only_physical_cores=True)
# 打印物理核心数
print(f"Number of physical cores: {N_CORES}")

# 导入pandas库，常用于数据处理和分析
import pandas as pd

# 从sklearn.ensemble导入两个回归模型：HistGradientBoostingRegressor和RandomForestRegressor
# 从sklearn.model_selection导入GridSearchCV和KFold，用于参数搜索和交叉验证
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold

# 初始化模型字典，包括随机森林回归器和直方图梯度提升回归器，并设置一些初始参数
models = {
    "Random Forest": RandomForestRegressor(
        min_samples_leaf=5, random_state=0, n_jobs=N_CORES
    ),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_leaf_nodes=15, random_state=0, early_stopping=False
    ),
}

# 初始化参数网格字典，为每个模型设定一组待搜索的参数
param_grids = {
    "Random Forest": {"n_estimators": [10, 20, 50, 100]},
    "Hist Gradient Boosting": {"max_iter": [10, 20, 50, 100, 300, 500]},
}

# 初始化交叉验证分割器，设定分割数为4，随机打乱，固定随机种子以确保可重复性
cv = KFold(n_splits=4, shuffle=True, random_state=0)

# 初始化一个空列表用于存储结果
results = []

# 遍历模型字典，对每个模型执行网格搜索，并将结果添加到结果列表中
for name, model in models.items():
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        return_train_score=True,
        cv=cv,
    ).fit(X, y)
    result = {"model": name, "cv_results": pd.DataFrame(grid_search.cv_results_)}
    results.append(result)

# 导入Plotly颜色和绘图模块，用于结果可视化
import plotly.colors as colors
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt

# 初始化一个包含两个子图的图形，共享y轴，分别展示训练时间与分数、预测时间与分数的关系
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=["Train time vs score", "Predict time vs score"],
)

# 获取模型名称和为每个模型分配颜色
model_names = [result["model"] for result in results]
colors_list = colors.qualitative.Plotly * (
    len(model_names) // len(colors.qualitative.Plotly) + 1
)

# 遍历每个模型的结果，添加散点图和折线图到图形中
for idx, result in enumerate(results):
    cv_results = result["cv_results"].round(3)
    model_name = result["model"]
    param_name = list(param_grids[model_name].keys())[0]
    cv_results[param_name] = cv_results["param_" + param_name]
    cv_results["model"] = model_name

    # 为训练时间和分数关系图添加散点图和折线图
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

    # 获取并修改散点图和折线图的颜色，然后将它们添加到主图中
    scatter_trace = scatter_fig["data"][0]
    line_trace = line_fig["data"][0]
    scatter_trace.update(marker=dict(color=colors_list[idx]))
    line_trace.update(line=dict(color=colors_list[idx]))
    fig.add_trace(scatter_trace, row=1, col=1)
    fig.add_trace(line_trace, row=1, col=1)

    # 为预测时间和分数关系图添加散点图和折线图，操作同上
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

# 更新图形的布局，包括轴标题、图例位置和主标题
fig.update_layout(
    xaxis=dict(title="Train time (s) - lower is better"),
    yaxis=dict(title="Test R2 score - higher is better"),
    xaxis2=dict(title="Predict time (s) - lower is better"),
    legend=dict(x=0.72, y=0.05, traceorder="normal", borderwidth=1),
    title=dict(x=0.5, text="Speed-score trade-off of tree-based ensembles"),
)
plt.show()