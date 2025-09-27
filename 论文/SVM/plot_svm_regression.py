"""
===================================================================
Support Vector Regression (SVR) using linear and non-linear kernels
===================================================================

Toy example of 1D regression using linear, polynomial and RBF kernels.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVR

# %%
# Generate sample data
# --------------------
# 生成随机数据作为样本输入
#X = np.sort(5 * np.random.rand(40, 1), axis=0)
# 根据输入X计算对应的正弦值作为目标输出
#y = np.sin(X).ravel()

# 为目标值添加噪声，每五个点添加一次，模拟现实情况中的数据噪声
#y[::5] += 3 * (0.5 - np.random.rand(8))


file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/NO_EPV.xlsx'  # 确保这里的路径是你文件的实际路径
data = pd.read_excel(file_path)

# 分割数据
X = data.iloc[:, 1:]  # 使用文件中除第一列之外的所有列作为输入特征
y = data.iloc[:, 0]   # 使用文件中的第一列作为目标变量

# 注意：这里不再需要生成随机数据和计算y的正弦值，也不需要添加噪声
# 因为我们直接使用文件中的实际数据作为X和y
# %%
# Fit regression model
# --------------------
# 使用RBF核的SVR
svr_rbf = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
# 使用线性核的SVR
svr_lin = SVR(kernel="linear", C=100, gamma="auto")
# 使用多项式核的SVR
svr_poly = SVR(kernel="poly", C=100, gamma="auto", degree=3, epsilon=0.1, coef0=1)

# %%
# Look at the results
# -------------------
# 设置线宽
lw = 2

# 将三种核的模型放入列表中
svrs = [svr_rbf, svr_lin, svr_poly]
# 对应的核标签
kernel_label = ["RBF", "Linear", "Polynomial"]
# 模型颜色
model_color = ["m", "c", "g"]

# 创建一个图形框，在其中绘制三个子图
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 10), sharey=True)
for ix, svr in enumerate(svrs):
    # 对每个模型进行拟合，并绘制结果
    axes[ix].plot(
        X,
        svr.fit(X, y).predict(X),
        color=model_color[ix],
        lw=lw,
        label="{} model".format(kernel_label[ix]),
    )
    # 绘制支持向量
    axes[ix].scatter(
        X[svr.support_].iloc[:, 0],
        y[svr.support_],
        facecolor="none",
        edgecolor=model_color[ix],
        s=50,
        label="{} support vectors".format(kernel_label[ix]),
    )
    # 绘制其他训练数据点
    axes[ix].scatter(
        X[np.setdiff1d(np.arange(len(X)), svr.support_)],
        y[np.setdiff1d(np.arange(len(X)), svr.support_)],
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
