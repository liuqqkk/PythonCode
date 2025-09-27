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
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.xlsx')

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
dump(scaler, R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_US\scaler_svlr_US_SHAP.joblib')
dump(best_svr, R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SVLR_US\svlr_US_SHAP.joblib')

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
import joblib
import matplotlib.pyplot as plt

# 定义背景数据（随机采样训练数据的一部分）
background_data = shap.sample(X_train_scaled, 100, random_state=42)

# 创建 SHAP KernelExplainer
explainer = shap.KernelExplainer(
    lambda X: best_svr.predict(combined_kernel(X, X_train_scaled)),
    background_data
)

# 定义并行化计算 SHAP 值的函数
def compute_shap_values(index):
    shap_value = explainer.shap_values(X_test_scaled[index].reshape(1, -1), nsamples=100)
    return shap_value

# 使用并行计算 SHAP 值
shap_values = joblib.Parallel(n_jobs=-1, backend='loky')(
    joblib.delayed(compute_shap_values)(i) for i in range(len(X_test_scaled))
)

# 转换 SHAP 值为数组
shap_values = np.array(shap_values).squeeze()

# 绘制特征重要性汇总图
shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns)
plt.savefig('D:/PyCharm 2023.3.4/代码/pythonProject/代码/实验/SHAP/BB/shap_US.png')
plt.close()

# 创建保存单特征依赖图的文件夹
output_dir = R"D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\SHAP\US"
os.makedirs(output_dir, exist_ok=True)

# 定义并行保存 SHAP 依赖图的函数
def save_dependence_plot(feature_index):
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feature_index, shap_values, X_test_scaled, feature_names=X.columns, show=False)
    plt.savefig(os.path.join(output_dir, f"SHAP_US_{X.columns[feature_index]}.png"))
    plt.close()

# 使用多进程保存每个特征的 SHAP 依赖图
with joblib.Parallel(n_jobs=-1, backend='loky') as parallel:
    parallel(
        joblib.delayed(save_dependence_plot)(i) for i in range(len(X.columns))
    )
