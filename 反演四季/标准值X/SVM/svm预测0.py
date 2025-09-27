import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/Predict_California/Precict/US20161201.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 预处理新数据
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征
X_new_to_standardize = X_new.iloc[:, :7]  # 假设需要标准化的列
X_new_not_to_standardize = X_new.iloc[:, 7:]  # 假设不需要标准化的列

# 加载之前保存的标准化对象
scaler_loaded = load('scaler_svm_US.joblib')

# 使用加载的标准化对象对新数据进行标准化
X_new_std = scaler_loaded.transform(X_new)

# 将标准化后的数据与未标准化的数据合并
X_new_processed = np.hstack((X_new_std, X_new_not_to_standardize))

# 步骤3: 加载模型并进行预测
svr_rbf = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_rbf_US0.joblib')  # 请替换为实际路径
svr_lin = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_lin_US0.joblib')  # 请替换为实际路径
svr_poly = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/SVM/svr_poly_US0.joblib')  # 请替换为实际路径

predictions_rbf = svr_rbf.predict(X_new_processed)
predictions_lin = svr_lin.predict(X_new_processed)
predictions_poly = svr_poly.predict(X_new_processed)

# 输出预测结果
predictions_df = pd.DataFrame({
    "RBF": predictions_rbf,
    "Linear": predictions_lin,
    "Polynomial": predictions_poly
})
# 保存预测结果到Excel文件
predictions_df.to_excel('F:/AAAocean/a_daima/Predict_California/Precict/20161201SVM0.xlsx', index=False)

