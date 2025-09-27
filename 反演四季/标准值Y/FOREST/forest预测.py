import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

from sklearn.preprocessing import MinMaxScaler

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/Predict_California/201612/DOHCA201612.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load('scaler_US_BOTH.joblib ')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
hgb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/反演/FOREST/hist_gradient_boosting_best_US_BOTH.joblib')
#hgb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/FOREST/hist_gradient_boosting_best.joblib')
rfb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/反演/FOREST/random_forest_best_US_BOTH.joblib')
#rfb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/FOREST/random_forest_best.joblib')
predictions_hgb = hgb.predict(X_new_std)
predictions_rfb = rfb.predict(X_new_std)

# 输出预测结果
predictions_hgb = pd.DataFrame({"hgb": predictions_hgb})
predictions_rfb = pd.DataFrame({"rfb": predictions_rfb})

# 保存预测结果到Excel文件
predictions_hgb.to_excel(R'F:\Data\ARGO\us_both\predict\201612forest_hgb.xlsx', index=False)
predictions_rfb.to_excel(R'F:\Data\ARGO\us_both\predict\201612forest_rfb.xlsx', index=False)