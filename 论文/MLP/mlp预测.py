import pandas as pd
import numpy as np
import xgboost as xgb
from joblib import load

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/xgboost/data/ALL20161202.xlsx'  # 请替换为实际路径
new_data = pd.read_excel(new_data_path)

# 步骤2: 提取特征
X_new = new_data.iloc[:, 1:]  # 假设第一列不是特征

# 步骤3: 加载模型并进行预测
mlp = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/mlp/trained_model.joblib')

predictions_mlp = mlp.predict(X_new)

# 步骤4: 输出预测结果
predictions_df = pd.DataFrame({
    "xgboost": predictions_mlp
})
# 保存预测结果到Excel文件
predictions_df.to_excel('F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/mlp/201701/xgboost20161202.xlsx', index=False)
