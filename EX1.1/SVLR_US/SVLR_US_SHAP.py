import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from joblib import dump, load
import shap
import os

# --- 全局中文与字体大小 ---
plt.rcParams['font.sans-serif'] = ['SimHei']      # 中文支持
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({
    'font.size': 24,        # 全局默认字体
    'axes.titlesize': 24,   # 图标题
    'axes.labelsize': 24,   # 轴标签
    'xtick.labelsize': 24,  # x 轴刻度
    'ytick.labelsize': 24,  # y 轴刻度
    'legend.fontsize': 24   # 图例
})

# 自定义高斯核函数（RBF）
def my_rbf_kernel(X, Y, length_scale=1.0):
    if len(X.shape) == 1:
        X = X[:, np.newaxis]
    if len(Y.shape) == 1:
        Y = Y[:, np.newaxis]
    dists = np.sum((X[:, np.newaxis] - Y[np.newaxis, :]) ** 2, axis=2)
    K = np.exp(-dists / (2 * length_scale ** 2))
    return K

# 自定义组合核函数
def combined_kernel(X, Y):
    linear_kernel = np.dot(X, Y.T)
    rbf_kernel = my_rbf_kernel(X, Y, length_scale=1.5)
    return 0.3 * linear_kernel + 0.7 * rbf_kernel

# 数据加载
data = pd.read_excel('D:/PyCharm 2023.3.4/Code/pythonProject/Code/反演新风速数据/ARGO_BB.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 手动划分训练集和测试集
total_samples = len(data)
split_index = int(0.8 * total_samples)

X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# 标准化处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义评估函数
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

# 定义参数网格
param_grid = {
    'C': [1000],
    'gamma': [0.001],
    'epsilon': [0.01],
    'tol': [0.1]
}

# 自定义核函数类，避免 lambda
class CombinedKernelSVR(SVR):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _get_kernel(self, X, Y):
        return combined_kernel(X, Y)

# 初始化 SVR 并使用自定义核
svr = CombinedKernelSVR(kernel='precomputed')

# 计算预定义核矩阵
K_train = combined_kernel(X_train_scaled, X_train_scaled)

# 使用 GridSearchCV 进行参数调优
grid_search = GridSearchCV(SVR(kernel='precomputed'), param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(K_train, y_train)

# 输出最佳参数
print(f"最佳参数: {grid_search.best_params_}")

# 使用最佳参数进行预测
best_svr = grid_search.best_estimator_
K_test = combined_kernel(X_test_scaled, X_train_scaled)
y_pred_best = best_svr.predict(K_test)

# 计算最佳模型的评估指标
r2_best, rmse_best, mae_best = evaluate_model(y_test, y_pred_best)
print(f"最佳组合核 R^2: {r2_best:.3f}, RMSE: {rmse_best:.3f}, MAE: {mae_best:.3f}")

# 保存标准化对象和模型
dump(scaler, R'D:\PyCharm 2023.3.4\Code\pythonProject\Code\EX1.1\SVLR_BB\scaler_svlr_BB_SHAP.joblib')
dump(best_svr, R'D:\PyCharm 2023.3.4\Code\pythonProject\Code\EX1.1\SVLR_BB\svlr_BB_SHAP.joblib')

# 可视化真实值与预测值的对比
plt.figure(figsize=(18, 5))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.xlabel('真实值')
plt.ylabel('预测值')
plt.title('最佳组合核')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.tight_layout()
plt.show()

# === SHAP 分析 ===
# 定义背景数据（随机采样训练数据的一部分）
background_data = shap.sample(X_train_scaled, 200, random_state=42)  # 随机选择100个样本作为背景数据
#background_data = X_train_scaled

# 创建 SHAP KernelExplainer with approximation
explainer = shap.KernelExplainer(lambda X: best_svr.predict(combined_kernel(X, X_train_scaled)),background_data)

# 计算测试数据的 SHAP 值（使用 approximation 模式）
shap_values = explainer.shap_values(X_test_scaled, nsamples=200)  # 降低采样数以加快计算
#shap_values = explainer.shap_values(X_test_scaled)

# 选择特定的特征（例如：只显示特征 'feature1', 'feature2', 'feature3'）
selected_features = ['CHL', 'SLA', 'SST', 'SSS', 'Windstress', 'Windspeed', 'LON', 'LAT', 'Spring', 'Summer', 'Autumn', 'Winter']

# 获取对应特征的索引
selected_indices = [X.columns.get_loc(feature) for feature in selected_features]

# 筛选 SHAP 值
shap_values_selected = np.column_stack([shap_values[:, idx] for idx in selected_indices])

# 筛选测试数据
X_test_selected = X_test_scaled[:, selected_indices]

# === SHAP 分析（保持你原本的背景集与 nsamples 设置） ===
# -----------------------------------------------------------
# ① 汇总图（仅选定特征）+ 可调 colorbar
plt.figure(figsize=(12, 8))
shap.summary_plot(
    shap_values_selected,
    X_test_selected,
    feature_names=selected_features,
    show=False,
    plot_size=(12, 8)
)

# 获取当前图和所有 axes（第一个是主图，最后一个是 colorbar）
fig = plt.gcf()
main_ax, cbar_ax = fig.axes[0], fig.axes[-1]

# 主图调节
main_ax.tick_params(axis='both', labelsize=22)
main_ax.set_xlabel(main_ax.get_xlabel(), fontsize=22)

# colorbar 调节
cbar_ax.tick_params(axis='both', labelsize=22)
cbar_label = cbar_ax.get_ylabel()
if cbar_label:
    cbar_ax.set_ylabel(cbar_label, fontsize=22)

plt.tight_layout()
plt.savefig(
    r'D:/PyCharm 2023.3.4/Code/pythonProject/Code/EX1.1/SHAP/1/shap_BB_selected.png',
    dpi=300
)
plt.close()

# -----------------------------------------------------------
# ② 汇总图（全部特征）+ 可调 colorbar
plt.figure(figsize=(14, 8))
shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=X.columns,
    show=False,
    plot_size=(14, 8)
)

fig = plt.gcf()
main_ax, cbar_ax = fig.axes[0], fig.axes[-1]

# 主图调节
main_ax.tick_params(axis='both', labelsize=22)
main_ax.set_xlabel(main_ax.get_xlabel(), fontsize=22)

# colorbar 调节
cbar_ax.tick_params(axis='both', labelsize=22)
cbar_label = cbar_ax.get_ylabel()
if cbar_label:
    cbar_ax.set_ylabel(cbar_label, fontsize=22)

plt.tight_layout()
plt.savefig(
    r'D:/PyCharm 2023.3.4/Code/pythonProject/Code/EX1.1/SHAP/1/shap_BB.png',
    dpi=300
)
plt.close()

# -----------------------------------------------------------
# ① 汇总图（仅选定特征）+ 可调 colorbar
plt.figure(figsize=(12, 8))
shap.summary_plot(
    shap_values_selected,
    X_test_selected,
    feature_names=selected_features,
    show=False,
    plot_size=(12, 8)
)

# 获取当前图和所有 axes（第一个是主图，最后一个是 colorbar）
fig = plt.gcf()
main_ax, cbar_ax = fig.axes[0], fig.axes[-1]

# 主图调节
main_ax.tick_params(axis='both', labelsize=20)
main_ax.set_xlabel(main_ax.get_xlabel(), fontsize=20)

# colorbar 调节
cbar_ax.tick_params(axis='both', labelsize=20)
cbar_label = cbar_ax.get_ylabel()
if cbar_label:
    cbar_ax.set_ylabel(cbar_label, fontsize=20)

plt.tight_layout()
plt.savefig(
    r'D:/PyCharm 2023.3.4/Code/pythonProject/Code/EX1.1/SHAP/1/shap_BB_selected.png',
    dpi=300
)
plt.close()


# -----------------------------------------------------------
# ② 汇总图（全部特征）+ 可调 colorbar
plt.figure(figsize=(14, 8))
shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=X.columns,
    show=False,
    plot_size=(14, 8)
)

fig = plt.gcf()
main_ax, cbar_ax = fig.axes[0], fig.axes[-1]

# 主图调节
main_ax.tick_params(axis='both', labelsize=20)
main_ax.set_xlabel(main_ax.get_xlabel(), fontsize=20)

# colorbar 调节
cbar_ax.tick_params(axis='both', labelsize=20)
cbar_label = cbar_ax.get_ylabel()
if cbar_label:
    cbar_ax.set_ylabel(cbar_label, fontsize=20)

plt.tight_layout()
plt.savefig(
    r'D:/PyCharm 2023.3.4/Code/pythonProject/Code/EX1.1/SHAP/1/shap_BB.png',
    dpi=300
)
plt.close()

# -----------------------------------------------------------
# ③ 单特征依赖图（循环）——固定位置和标题对齐
output_dir = r"D:\PyCharm 2023.3.4\Code\pythonProject\Code\EX1.1\SHAP\1"
os.makedirs(output_dir, exist_ok=True)

# 先定义好各轴在 figure 上的统一位置
scatter_pos = [0.10, 0.12, 0.75, 0.80]  # [left, bottom, width, height]
cbar_pos    = [0.87, 0.12, 0.02, 0.80]  # 色条的统一位置

for feature in X.columns:
    # 1) 让 SHAP 在临时 Figure 上画出 dependence plot，不显示
    shap.dependence_plot(
        feature,
        shap_values,
        X_test_scaled,
        feature_names=X.columns,
        show=False,
        dot_size=18
    )

    fig = plt.gcf()
    ax_scatter = fig.axes[0]
    # 色条一般是第二个轴
    ax_cbar    = fig.axes[1] if len(fig.axes) > 1 else None

    # 2) 强制把散点轴挪到统一位置
    ax_scatter.set_position(scatter_pos)
    # 3) 强制把色条轴挪到统一位置，并放大刻度／标签
    if ax_cbar is not None:
        ax_cbar.set_position(cbar_pos)
        ax_cbar.tick_params(labelsize=20)
        cbar_label = ax_cbar.get_ylabel()
        if cbar_label:
            ax_cbar.set_ylabel(cbar_label, fontsize=20)

    # 4) 调整散点轴上的标题和坐标轴字体
    ax_scatter.set_title(feature, x=0.0, ha='left', fontsize=20, pad=10)
    ax_scatter.set_xlabel(ax_scatter.get_xlabel(), fontsize=20)
    ax_scatter.set_ylabel(ax_scatter.get_ylabel(), fontsize=20)
    ax_scatter.tick_params(labelsize=20)

    # 5) 保存并关闭
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"SHAP_BB_{feature}.png"), dpi=300)
    plt.close()

    # -----------------------------------------------------------
    # ③ 单特征依赖图（4x2 网格） - 调整字体、dot_size、colorbar & 缩小子图
    # 使子图更紧凑
    grid_features = ['CHL', 'SLA', 'SST', 'SSS', 'Windstress', 'Windspeed', 'LON', 'LAT']
    output_dir = r'D:/PyCharm 2023.3.4/Code/pythonProject/Code/EX1.1/SHAP/1'
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(14, 20), constrained_layout=True)
    for ax, feat in zip(axes.flatten(), grid_features):
        fig = plt.gcf()
        n_before = len(fig.axes)
        shap.dependence_plot(
            feat, shap_values, X_test_scaled,
            feature_names=X.columns, ax=ax,
            show=False, dot_size=12
        )
        # 调整 colorbar 字体
        cbar_ax = fig.axes[-1]
        cbar_ax.tick_params(labelsize=22)
        if cbar_ax.get_ylabel():
            cbar_ax.set_ylabel(cbar_ax.get_ylabel(), fontsize=22)
        # 标题和坐标字体
        ax.set_title(feat, x=0.02, ha='left', fontsize=26, pad=12)
        ax.tick_params(axis='both', labelsize=22)
        ax.set_xlabel(ax.get_xlabel(), fontsize=22)
        ax.set_ylabel(ax.get_ylabel(), fontsize=22)
    fig.savefig(os.path.join(output_dir, 'SHAP_BB_4x2_grid.png'), dpi=300)
    plt.close(fig)
