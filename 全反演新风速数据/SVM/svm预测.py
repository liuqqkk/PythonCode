import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 步骤1: 加载新数据
new_data_path = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO_BB_YAOGAN.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM\scaler_svm_BB.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
svr_rbf = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM\svr_rbf_BB.joblib')  # 请替换为实际路径
svr_lin = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM\svr_lin_BB.joblib')  # 请替换为实际路径
svr_poly = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\SVM\svr_poly_BB.joblib')  # 请替换为实际路径

predictions_rbf = svr_rbf.predict(X_new_std)
predictions_lin = svr_lin.predict(X_new_std)
predictions_poly = svr_poly.predict(X_new_std)

# 输出预测结果
predictions_rbf = pd.DataFrame({"doh": predictions_rbf})
predictions_lin = pd.DataFrame({"doh": predictions_lin})
predictions_poly = pd.DataFrame({"doh": predictions_poly})

combined_rbf = pd.concat([predictions_rbf, reference], axis=1)
combined_lin = pd.concat([predictions_lin, reference], axis=1)
combined_poly = pd.concat([predictions_poly, reference], axis=1)

# 保存预测结果到Excel文件
combined_rbf.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO\BB\YAOGAN_BB_rbf.xlsx', index=False)
combined_lin.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO\BB\YAOGAN_BB_lin.xlsx', index=False)
combined_poly.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\全反演新风速数据\ARGO\BB\YAOGAN_BB_poly.xlsx', index=False)

