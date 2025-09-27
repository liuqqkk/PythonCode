import torch
import pandas as pd
import numpy as np
from mlp_US import MLP  # 确保导入模型定义
from joblib import load

# 步骤1: 加载新数据
new_data_path = R'E:\AOcean\a_daima\Predict_US\predict_all\ALL\M\DOHUS201612.xlsx'
new_data = pd.read_excel(new_data_path)

reference = pd.read_excel(new_data_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 步骤2: 提取特征并转换为 Tensor
X_new = new_data.iloc[:, 1:].values  # 假设第一列不是特征
X_new_tensor = torch.tensor(X_new, dtype=torch.float32)

# 步骤3: 加载模型并进行预测
model = load(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\MLP\mlp_BB.joblib')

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
predictions_df = pd.DataFrame({"DOH": predictions_np.flatten()})

combined = pd.concat([predictions_df, reference], axis=1)

# 保存预测结果到 Excel 文件
combined.to_excel(R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\201612seasons\201612BB_mlp.xlsx', index=False)
