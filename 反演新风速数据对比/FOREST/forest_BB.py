import pandas as pd
import numpy as np
import plotly.colors as colors
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
from joblib import dump

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据对比/ARGO_BB_ALL_特别.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.5 * total_samples)

# 手动划分训练集和测试集
X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化训练数据和测试数据
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)  # 训练集进行fit和transform
X_test_std = scaler.transform(X_test)  # 测试集仅进行transform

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
    grid_search.fit(X_train_std, y_train)  # 使用标准化后的训练数据进行训练

    # 保存网格搜索得到的最佳模型
    model_name = name.replace(" ", "_").lower()
    dump(grid_search.best_estimator_, f'{model_name}_best_BB_ALL_特别.joblib')
    print(f"{model_name}_best_BB_ALL_特别.joblib 保存成功。")

    # 在测试集上进行预测并计算评估指标
    y_pred = grid_search.best_estimator_.predict(X_test_std)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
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
dump(scaler, 'scaler_BB.joblib')
print("标准化器保存成功。")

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

# 更新图形布局并显示评估指标
fig.update_layout(
    xaxis=dict(title="Train time (s) - lower is better"),
    yaxis=dict(title="Test R2 score - higher is better"),
    xaxis2=dict(title="Predict time (s) - lower is better"),
    legend=dict(x=0.72, y=0.05, traceorder="normal", borderwidth=1),
    title=dict(x=0.5, text="Speed-score trade-off of tree-based ensembles"),
    annotations=[
        dict(
            x=0.5,
            y=-0.1,
            showarrow=False,
            text=f"Model: {result['model']}, R2: {result['r2']:.3f}, RMSE: {result['rmse']:.3f}, MAE: {result['mae']:.3f}",
            xref="paper",
            yref="paper"
        ) for result in results
    ]
)
fig.show()  # 展示图形
