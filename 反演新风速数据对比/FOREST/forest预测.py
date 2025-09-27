import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 步骤1: 加载新数据
new_data_path = R'E:\AOcean\a_daima\Predict_US\predict_all\ALL\M\DOHUS201612.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\FOREST\scaler_US.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
hgb = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\FOREST\hist_gradient_boosting_best_US.joblib')
rfb = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\FOREST\random_forest_best_US.joblib')
predictions_hgb = hgb.predict(X_new_std)
predictions_rfb = rfb.predict(X_new_std)

# 输出预测结果
predictions_hgb = pd.DataFrame({"hgb": predictions_hgb})
predictions_rfb = pd.DataFrame({"rfb": predictions_rfb})

combined_hgb = pd.concat([predictions_hgb, reference], axis=1)
combined_rfb = pd.concat([predictions_rfb, reference], axis=1)

# 保存预测结果到Excel文件
combined_hgb.to_excel(R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\201612seasons\201612US_hgb.xlsx', index=False)
combined_rfb.to_excel(R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\201612seasons\201612US_rfb.xlsx', index=False)



