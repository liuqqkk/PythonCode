import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

from sklearn.preprocessing import MinMaxScaler

# 步骤1: 加载新数据
data_X = pd.read_excel(R'F:\AAAocean\a_daima\Predict_AS\predict_all\ALL\X\DOHAS201612.xlsx')  # 请替换为实际路径
data_Y = pd.read_excel(R'F:\AAAocean\a_daima\Predict_AS\predict_all\ALL\Y\DOHAS201612.xlsx')  # 请替换为实际路径
reference_file_path = R'F:\AAAocean\a_daima\Predict_AS\predict_all\ALL\DOHAS201612.xlsx'  # 参考文件路径、

reference_df = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

#X_X = data_X.iloc[:, [0] + list(range(7, 13))]  # 提取第一列和第8到第13列
#X_Y = data_Y.iloc[:, :7]  # 提取第一列到第7列

#print("X_X 的列名:", X_X.columns.tolist())

# 步骤2: 预处理新数据
X_X = data_X.iloc[:, 1:]  # 假设第一列不是特征
X_Y = data_Y.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_X = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\FOREST\scaler_AS.joblib')
scaler_Y = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\scaler_RF_AS.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_X_std = scaler_X.transform(X_X)
X_Y_std = scaler_Y.transform(X_Y)

# 步骤3: 加载模型并进行预测
RF_X = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\FOREST\random_forest_best_AS.joblib')
RF_Y = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\random_forest_best_AS.joblib')
predictions_RF_X = RF_Y.predict(X_Y_std)
predictions_RF_Y = RF_Y.predict(X_Y_std)

predictions_RF = predictions_RF_X + predictions_RF_Y

predictions_RF = pd.DataFrame({"RF": predictions_RF})
predictions_RF_X = pd.DataFrame({"RF": predictions_RF_X})
predictions_RF_Y = pd.DataFrame({"RF": predictions_RF_Y})
# 输出预测结果

combined_df = pd.concat([predictions_RF, reference_df], axis=1)

# 保存预测结果到Excel文件
combined_df.to_excel(R'F:\AAAocean\a_daima\Predict_AS\predict_all\fanyan\201612\201612AS_RF.xlsx', index=False)
predictions_RF_X.to_excel(R'F:\AAAocean\a_daima\Predict_AS\predict_all\fanyan\201612\X\201612AS_RF.xlsx', index=False)
predictions_RF_Y.to_excel(R'F:\AAAocean\a_daima\Predict_AS\predict_all\fanyan\201612\Y\201612AS_RF.xlsx', index=False)

