import pandas as pd
import numpy as np
import xgboost as xgb
from joblib import load
from sklearn.preprocessing import StandardScaler

# 步骤1: 加载新数据
new_data_path = R'E:\AOcean\a_daima\Predict_US\predict_all\ALL\M\DOHUS201612.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 提取特征
X = new_data.iloc[:, 1:]  # 假设第一列不是特征

scaler = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\XGB\scaler_xgboost_US.joblib')

X_std = scaler.transform(X)

# 步骤3: 加载模型并进行预测
xgb = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\XGB\xgboost_US.joblib')

predictions_xgboost = xgb.predict(X_std)

# 步骤4: 输出预测结果
predictions_df = pd.DataFrame({"DOH": predictions_xgboost})

combined = pd.concat([predictions_df, reference], axis=1)

# 保存预测结果到Excel文件
combined.to_excel(R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\201612seasons\201612US_XGB.xlsx', index=False)
