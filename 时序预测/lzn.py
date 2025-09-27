import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import r2_score
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint
from sklearn.base import BaseEstimator, RegressorMixin

# 读取CSV文件数据
data = []
with open('D:\PyCharm 2023.3.4\代码\pythonProject\.venv\代码\论文\XGboost\data1.csv', 'r') as f:
    next(f)  # 跳过第一行
    for line in f:
        row = line.strip().split(',')
        data.append([float(row[0])])

# 将数据转换为numpy数组
data = np.array(data)
# 数据标准化
mean = np.mean(data)
std = np.std(data)
data = (data - mean) / std

# 创建训练和测试数据
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# 将数据转换为适合LSTM输入的格式
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), 0]
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)

look_back = 3
X_train, y_train = create_dataset(train_data, look_back)
X_test, y_test = create_dataset(test_data, look_back)

# 自定义LSTM Regressor类
class LSTMRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, units_1=128, units_2=64, units_3=32, dropout_1=0.1, dropout_2=0.1, dropout_3=0.1):
        self.units_1 = units_1
        self.units_2 = units_2
        self.units_3 = units_3
        self.dropout_1 = dropout_1
        self.dropout_2 = dropout_2
        self.dropout_3 = dropout_3
        self.model = None

    def fit(self, X, y):
        self.model = Sequential()
        self.model.add(LSTM(self.units_1, return_sequences=True, input_shape=(look_back, 1)))
        self.model.add(Dropout(self.dropout_1))
        self.model.add(LSTM(self.units_2, return_sequences=True))
        self.model.add(Dropout(self.dropout_2))
        self.model.add(LSTM(self.units_3, return_sequences=False))
        self.model.add(Dropout(self.dropout_3))
        self.model.add(Dense(1))
        self.model.compile(optimizer='adam', loss='mean_squared_error')
        self.model.fit(X, y, epochs=10, batch_size=16, verbose=2)
        return self

    def predict(self, X):
        return self.model.predict(X)

# 定义要优化的超参数范围
param_distributions = {
    'units_1': randint(64, 512),
    'units_2': randint(64, 256),
    'units_3': randint(32, 128),
    'dropout_1': uniform(0.1, 0.5),
    'dropout_2': uniform(0.1, 0.5),
    'dropout_3': uniform(0.1, 0.5)
}

# 使用随机搜索进行超参数优化
random_search = RandomizedSearchCV(
    estimator=LSTMRegressor(),
    param_distributions=param_distributions,
    n_iter=2,
    cv=5,
    verbose=2,
    random_state=42
)

# 训练优化后的模型
random_search.fit(X_train, y_train)

# 获取最佳超参数
best_params = random_search.best_params_
print('Best Parameters:', best_params)

# 使用最佳超参数创建模型
best_model = LSTMRegressor(**best_params)
best_model.fit(X_train, y_train)

# 评估最佳模型
loss = best_model.model.evaluate(X_test, y_test)
print('Test Loss:', loss)

# 使用最佳模型进行预测
y_pred = best_model.predict(X_test)
y_pred = y_pred * std + mean
y_test = y_test * std + mean
r2 = r2_score(y_test, y_pred)
print(f'R^2: {r2:.2f}')

# 绘制时序预测图
plt.figure(figsize=(12, 6))
plt.plot(range(len(y_test)), y_test, label='Actual')
plt.plot(range(len(y_pred)), y_pred, label='Predicted')
plt.xlabel('Time Step')
plt.ylabel('Air Temperature')
plt.title('Time Series Prediction')
plt.legend()
plt.text(0.05, 0.95, f'R^2: {r2:.4f}', transform=plt.gca().transAxes, fontsize=12, verticalalignment='top')
plt.savefig('time_series_prediction.png')
plt.show()