"""
===================================================================
Support Vector Regression (SVR) using linear and non-linear kernels
===================================================================

Toy example of 1D regression using linear, polynomial and RBF kernels.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


# %%
# Load sample data
# ----------------
file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx'  # 确保这里的路径是你文件的实际路径
data = pd.read_excel(file_path)

# Split data
X = data.iloc[:, 1:]  # 使用文件中除第一列之外的所有列作为输入特征
y = data.iloc[:, 0]  # 使用文件中的第一列作为目标变量

# 选择第一到六列进行标准化
X_to_standardize = X.iloc[:, :7]  # 选择要标准化的列
X_not_to_standardize = X.iloc[:, 7:]  # 选择不标准化的列

# 创建标准化器
scaler = StandardScaler()

# 对选定的列进行标准化
X_std = scaler.fit_transform(X_to_standardize)

# 将标准化后的数据与未标准化的数据合并
X_processed = np.hstack((X_std, X_not_to_standardize))

# %%
# Fit regression model
# --------------------
svr_rbf = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
svr_lin = SVR(kernel="linear", C=100, gamma="auto")
svr_poly = SVR(kernel="poly", C=100, gamma="auto", degree=3, epsilon=0.1, coef0=1)

# %%
# Look at the results
# -------------------
lw = 2

svrs = [svr_rbf, svr_lin, svr_poly]
kernel_label = ["RBF", "Linear", "Polynomial"]
model_color = ["m", "c", "g"]

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 10), sharey=True)
for ix, svr in enumerate(svrs):
    # 训练模型
    svr.fit(X_processed, y)

    # 对于每个模型进行预测
    y_pred = svr.predict(X_processed)

    r2 = r2_score(y, y_pred)
    print(f"{kernel_label[ix]} model R^2: {r2:.2f}")

    # 选择支持向量对应的行，并转换为Numpy数组以便绘图
    X_support_vectors = X.iloc[svr.support_, :].to_numpy()
    y_support_vectors = y.iloc[svr.support_].to_numpy()

    # 选择除支持向量外的其他数据点
    X_others = X.iloc[~X.index.isin(svr.support_), :].to_numpy()
    y_others = y.iloc[~y.index.isin(svr.support_)].to_numpy()

    # 绘制模型预测结果
    axes[ix].plot(
        X.to_numpy()[:, 0],
        y_pred,
        color=model_color[ix],
        lw=lw,
        label="{} model".format(kernel_label[ix]),
    )

    # 绘制支持向量
    axes[ix].scatter(
        X_support_vectors[:, 0],
        y_support_vectors,
        facecolor="none",
        edgecolor=model_color[ix],
        s=50,
        label="{} support vectors".format(kernel_label[ix]),
    )

    # 绘制其他训练数据点
    axes[ix].scatter(
        X_others[:, 0],
        y_others,
        facecolor="none",
        edgecolor="k",
        s=50,
        label="other training data",
    )

    # 设置图例位置
    axes[ix].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=1,
        fancybox=True,
        shadow=True,
    )

# 设置x轴和y轴标签
fig.text(0.5, 0.04, "data", ha="center", va="center")
fig.text(0.06, 0.5, "target", ha="center", va="center", rotation="vertical")
# 设置标题
fig.suptitle("Support Vector Regression", fontsize=14)
plt.show()

#dump(svr_rbf, 'svr_rbf.joblib')
#dump(svr_lin, 'svr_lin.joblib')
#dump(svr_poly, 'svr_poly.joblib')

print("模型保存成功。")

#dump(scaler, 'scaler_svm.joblib')

print("标准化对象保存成功。")