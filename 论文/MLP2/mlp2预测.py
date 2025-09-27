import torch
import pandas as pd
import numpy as np
from run1 import MLP  # 确保导入模型定义
from joblib import load

# 步骤1: 加载新数据
new_data_path = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/NO_EPV/DATA.xlsx'
new_data = pd.read_excel(new_data_path)

# 步骤2: 提取特征并转换为 Tensor
X_new = new_data.iloc[:, 1:].values  # 假设第一列不是特征
X_new_tensor = torch.tensor(X_new, dtype=torch.float32)

# 步骤3: 加载模型并进行预测
model = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/MLP2/mlp.joblib')

# 将模型设置为评估模式
model.eval()

# 将输入数据移动到 GPU 或 CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_new_tensor = X_new_tensor.to(device)
model = model.to(device)

# 使用 torch.no_grad() 上下文管理器进行预测
with torch.no_grad():
    predictions = model(X_new_tensor)

# 将预测结果移动回 CPU 并转换为 NumPy 数组
predictions_np = predictions.cpu().numpy()

# 步骤4: 输出预测结果
predictions_df = pd.DataFrame({
    "MLP_Predictions": predictions_np.flatten()
})
# 保存预测结果到 Excel 文件
predictions_df.to_excel('F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/NO_EPV/mlp1.xlsx', index=False)
