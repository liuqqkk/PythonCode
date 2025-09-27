import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 生成示例气温数据
np.random.seed(0)
data = np.sin(np.arange(1000) * 2 * np.pi / 100) + np.random.normal(size=1000) * 0.1
data = data.reshape(-1, 1)

# 数据归一化
scaler = MinMaxScaler(feature_range=(0, 1))
data_normalized = scaler.fit_transform(data)

# 创建时间序列数据
def create_dataset(data, time_steps):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps), 0])
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)

time_steps = 10
X, y = create_dataset(data_normalized, time_steps)

# 将数据集分为训练集和测试集
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 调整数据形状以符合LSTM输入要求
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# 构建LSTM模型
model = Sequential()
model.add(LSTM(units=50, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(units=1))
model.compile(optimizer='adam', loss='mean_squared_error')

# 训练模型
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

# 预测测试数据
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)

# 将 y_test 反归一化
y_test_actual = y_test.reshape(-1, 1)
y_test_actual = scaler.inverse_transform(y_test_actual)

# 计算 R²
r2 = r2_score(y_test_actual, predictions)
print(f'R²: {r2:.4f}')

# 可视化结果
plt.plot(data, label='Actual Data')
plt.plot(np.arange(train_size + time_steps, len(data)), predictions, label='Predictions')
plt.legend()
plt.title(f'Predictions vs Actual Data\nR²: {r2:.4f}')
plt.show()
