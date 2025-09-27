"""
===================================================================
Decision Tree Regression
===================================================================

A 1D regression with decision tree.

The :ref:`decision trees <tree>` is
used to fit a sine curve with addition noisy observation. As a result, it
learns local linear regressions approximating the sine curve.

We can see that if the maximum depth of the tree (controlled by the
`max_depth` parameter) is set too high, the decision trees learn too fine
details of the training data and learn from the noise, i.e. they overfit.
"""

# Import the necessary modules and libraries
import matplotlib.pyplot as plt
import numpy as np

from sklearn.tree import DecisionTreeRegressor

# Create a random dataset
#创建一个随机的数据集
rng = np.random.RandomState(1)#初始化一个随机数生成器，设置种子为1，以保证结果的可重现性。
X = np.sort(5 * rng.rand(80, 1), axis=0)#生成80个0到5之间的随机数，对它们进行排序，并将其形状设置为80x1的数组，作为特征矩阵。
y = np.sin(X).ravel()# 通过对X应用正弦函数，并将数组扁平化来生成目标值。
y[::5] += 3 * (0.5 - rng.rand(16))#给每五个目标值添加噪声，使数据更加真实且拟合起来更具挑战性。

# Fit regression model
regr_1 = DecisionTreeRegressor(max_depth=2)#创建了一个最大深度为2的决策树回归器。
regr_2 = DecisionTreeRegressor(max_depth=5)#创建了一个最大深度为5的决策树回归器。
regr_1.fit(X, y)#拟合
regr_2.fit(X, y)#拟合

# Predict
X_test = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]#创建一个测试数据集，用于评估模型在连续数据点上的表现。
#对测试数据集进行预测，生成两组预测值y_1和y_2，分别对应于两个不同深度的决策树回归器。
y_1 = regr_1.predict(X_test)
y_2 = regr_2.predict(X_test)

# Plot the results
plt.figure()
plt.scatter(X, y, s=20, edgecolor="black", c="darkorange", label="data")
plt.plot(X_test, y_1, color="cornflowerblue", label="max_depth=2", linewidth=2)
plt.plot(X_test, y_2, color="yellowgreen", label="max_depth=5", linewidth=2)
plt.xlabel("data")
plt.ylabel("target")
plt.title("Decision Tree Regression")
plt.legend()
plt.show()
