from math import sqrt
import pandas as pd
import numpy as np
from matplotlib import pyplot
from pandas import DataFrame
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM

# 将数据转换为监督学习问题的格式
def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = DataFrame(data)
    cols, names = [], []
    # 输入序列 (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    # 输出序列 (t, t+1, ... t+n)
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg

# 准备数据
def prepare_data(filepath, n_in, n_out=30, train_proportion=0.8):
    dataset = pd.read_csv(filepath)
    values = dataset.values
    values = values.astype('float32')
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values)
    reframed = series_to_supervised(scaled, n_in, n_out)
    n_vars = dataset.shape[1]
    contain_vars = [('var%d(t-%d)' % (j, i)) for i in range(1, n_in+1) for j in range(1, n_vars+1)]
    data = reframed[contain_vars + [('var1(t)')]]
    col_names = ['Air_Temperature', 'Relative_Humidity', 'Sea_Level_Pressure', 'V_wind', 'U_wind']
    contain_vars = [('{}_t-{}'.format(col_names[j], i)) for i in range(1, n_in+1) for j in range(n_vars)]
    data.columns = contain_vars + ['Air_Temperature(t)']
    values = data.values
    n_train = round(data.shape[0]*train_proportion)
    train = values[:n_train, :]
    test = values[n_train:, :]
    train_X, train_y = train[:, :-1], train[:, -1]
    test_X, test_y = test[:, :-1], test[:, -1]
    train_X = train_X.reshape((train_X.shape[0], n_in, n_vars))
    test_X = test_X.reshape((test_X.shape[0], n_in, n_vars))
    return scaler, data, train_X, train_y, test_X, test_y, dataset

# 定义LSTM模型
def fit_lstm(data_prepare, n_neurons=50, n_batch=72, n_epoch=100):
    train_X = data_prepare[2]
    train_y = data_prepare[3]
    test_X = data_prepare[4]
    test_y = data_prepare[5]
    model = Sequential()
    model.add(LSTM(n_neurons, input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Dense(1))
    model.compile(loss='mae', optimizer='adam')
    history = model.fit(train_X, train_y, epochs=n_epoch, batch_size=n_batch, validation_data=(test_X, test_y), verbose=0, shuffle=False)
    pyplot.plot(history.history['loss'], color='blue', label='train')
    pyplot.plot(history.history['val_loss'], color='yellow',label='test')
    pyplot.legend(["train", "test"])
    pyplot.show()
    return model

# 预测
def lstm_predict(model, data_prepare):
    scaler = data_prepare[0]
    test_X = data_prepare[4]
    test_y = data_prepare[5]
    yhat = model.predict(test_X)
    inv_yhat = scaler.inverse_transform(np.concatenate((test_X.reshape((test_X.shape[0], -1)), yhat), axis=1))[:,-1]
    inv_y = scaler.inverse_transform(np.concatenate((test_X.reshape((test_X.shape[0], -1)), test_y.reshape((len(test_y), -1))), axis=1))[:,-1]
    return inv_yhat, inv_y

# 评估预测结果
def evaluate_forecasts(test, forecasts):
    rmse_dic = {}
    for i in range(len(forecasts)):
        rmse = sqrt(mean_squared_error(test[:, i], forecasts[i]))
        rmse_dic['t+' + str(i+1) + ' RMSE'] = rmse
    return rmse_dic

# 主程序
filepath = "data.csv"
n_in = 15
n_vars = 5
n_neuron = 50
n_batch = 16
n_epoch = 200

data_prepare = prepare_data(filepath, n_in)
scaler, data, train_X, train_y, test_X, test_y, dataset = data_prepare
model = fit_lstm(data_prepare, n_neuron, n_batch, n_epoch)
inv_yhat, inv_y = lstm_predict(model, data_prepare)
rmse_dic = evaluate_forecasts(test_y.reshape((len(test_y), 1)), inv_yhat.reshape((len(inv_yhat), 1)))
print(rmse_dic)
