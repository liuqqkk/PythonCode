import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# 定义函数以预测并保存单个文件的结果
def 预测并保存(file_path, scaler_loaded, svr_rbf, svr_lin, svr_poly):
    # 加载新数据
    new_data = pd.read_excel(file_path)

    # 预处理新数据
    X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征
    X_new_to_standardize = X_new.iloc[:, :7]  # 假设需要标准化的列
    X_new_not_to_standardize = X_new.iloc[:, 7:]  # 假设不需要标准化的列

    # 使用加载的标准化对象对数据进行标准化
    X_new_std = scaler_loaded.transform(X_new_to_standardize)

    # 合并标准化和非标准化的数据
    X_new_processed = np.hstack((X_new_std, X_new_not_to_standardize))

    # 使用加载的模型进行预测
    predictions_rbf = svr_rbf.predict(X_new_processed)
    predictions_lin = svr_lin.predict(X_new_processed)
    predictions_poly = svr_poly.predict(X_new_processed)

    # 输出预测结果
    predictions_df = pd.DataFrame({
        "RBF": predictions_rbf,
        "Linear": predictions_lin,
        "Polynomial": predictions_poly
    })

    # 将预测结果保存到 Excel 文件
    output_filename = 'svr' + os.path.basename(file_path)[3:]  # 从输入文件名中提取数字部分
    output_path = os.path.join('F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/', output_filename)  # 替换为你希望保存的文件夹路径
    predictions_df.to_excel(output_path, index=False)

# 加载标准化器和模型
scaler_loaded = load('scaler_svm.joblib')
svr_rbf = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/SVM/svr_rbf.joblib')  # 请替换为实际路径
svr_lin = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/SVM/svr_lin.joblib')  # 请替换为实际路径
svr_poly = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/SVM/svr_poly.joblib')  # 请替换为实际路径

# 包含输入 Excel 文件的目录
input_folder = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/data/'

# 遍历目录中的所有 Excel 文件
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx') and file_name.startswith('ALL'):
        file_path = os.path.join(input_folder, file_name)
        预测并保存(file_path, scaler_loaded, svr_rbf, svr_lin, svr_poly)
