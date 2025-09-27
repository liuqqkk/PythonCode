import pandas as pd
import numpy as np
import xgboost as xgb
from joblib import load
from sklearn.preprocessing import StandardScaler

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/Predict_California/201612/DOHCA201612.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 提取特征
X = new_data.iloc[:, 1:]  # 假设第一列不是特征
scaler = StandardScaler()
X_new = scaler.fit_transform(X)

# 步骤3: 加载模型并进行预测
xgb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/反演/XGB/xgboost_US_BOTH.joblib')

predictions_xgboost = xgb.predict(X_new)

# 步骤4: 输出预测结果
predictions_df = pd.DataFrame({
    "xgboost": predictions_xgboost
})
# 保存预测结果到Excel文件
predictions_df.to_excel(R'F:\Data\ARGO\us_both\predict\201612XGB.xlsx', index=False)
