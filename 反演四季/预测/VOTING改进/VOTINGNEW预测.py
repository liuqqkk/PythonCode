import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

from sklearn.preprocessing import MinMaxScaler

# 步骤1: 加载新数据
data_X = pd.read_excel(R'F:\AAAocean\a_daima\Predict_US\predict_all\ALL\X\DOHUS201612.xlsx')  # 请替换为实际路径
data_Y = pd.read_excel(R'F:\AAAocean\a_daima\Predict_US\predict_all\ALL\Y\DOHUS201612.xlsx')  # 请替换为实际路径
reference_file_path = R'F:\AAAocean\a_daima\Predict_US\predict_all\ALL\DOHUS201612.xlsx'  # 参考文件路径、

reference_modle = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_X = data_X.iloc[:, 1:]  # 假设第一列不是特征
X_Y = data_Y.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_X = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\VOTING改进\scaler_voting_US.joblib')
scaler_Y = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\VOTING改进\scaler_voting_US.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_X_std = scaler_X.transform(X_X)
X_Y_std = scaler_Y.transform(X_Y)

# 步骤3: 加载模型并进行预测
modle_X = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\VOTING改进\voting_US.joblib')
modle_Y = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\VOTING改进\voting_US.joblib')
predictions_modle_X = modle_Y.predict(X_Y_std)
predictions_modle_Y = modle_Y.predict(X_Y_std)

predictions_modle = predictions_modle_X + predictions_modle_Y

predictions_modle = pd.DataFrame({"DOH": predictions_modle})
predictions_modle_X = pd.DataFrame({"TREE": predictions_modle_X})
predictions_modle_Y = pd.DataFrame({"TREE": predictions_modle_Y})
# 输出预测结果

combined_modle = pd.concat([predictions_modle, reference_modle], axis=1)

# 保存预测结果到Excel文件
combined_modle.to_excel(R'F:\AAAocean\a_daima\Predict_US\predict_all\fanyan\201612\201612US_VOTINGNEW.xlsx', index=False)
predictions_modle_X.to_excel(R'F:\AAAocean\a_daima\Predict_US\predict_all\fanyan\201612\X\201612US_VOTINGNEW.xlsx', index=False)
predictions_modle_Y.to_excel(R'F:\AAAocean\a_daima\Predict_US\predict_all\fanyan\201612\Y\201612US_VOTINGNEW.xlsx', index=False)

