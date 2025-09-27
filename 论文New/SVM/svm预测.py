import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/Predict_BB/Predict/ALL20161202.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 加载之前保存的标准化对象
scaler_loaded = load('scaler_svm.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 步骤3: 加载模型并进行预测
svr_rbf = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_rbf.joblib')  # 请替换为实际路径
svr_lin = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_lin.joblib')  # 请替换为实际路径
svr_poly = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_poly.joblib')  # 请替换为实际路径

predictions_rbf = svr_rbf.predict(X_new_std)
predictions_lin = svr_lin.predict(X_new_std)
predictions_poly = svr_poly.predict(X_new_std)

# 输出预测结果
predictions_rbf = pd.DataFrame({"Rbf": predictions_rbf})
predictions_lin = pd.DataFrame({"Lin": predictions_lin})
predictions_poly = pd.DataFrame({"Poly": predictions_poly})

# 保存预测结果到Excel文件
predictions_rbf.to_excel('F:/AAAocean/a_daima/Predict_BB/Predict/20161201SVM_rbf.xlsx', index=False)
predictions_lin.to_excel('F:/AAAocean/a_daima/Predict_BB/Predict/20161201SVM_lin.xlsx', index=False)
predictions_poly.to_excel('F:/AAAocean/a_daima/Predict_BB/Predict/20161201SVM_poly.xlsx', index=False)

