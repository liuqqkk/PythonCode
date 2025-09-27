import os
import torch
import random
import numpy
import joblib
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 设置随机种子
seed = 1129
random.seed(seed)
numpy.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = str(seed)

# 构建神经网络模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(6, 108),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(108, 54),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(54, 27),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(27, 9),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(9, 1)
        )

    def forward(self, x):
        return self.layers(x)

# 加载数据
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASY\MLP_AS_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]
y = data.iloc[:, 0]

# 确保列名为字符串
X.columns = X.columns.astype(str)

# 标准化处理
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 使用全部数据进行标准化

# 转换为Tensor
X_scaled = torch.tensor(X_scaled, dtype=torch.float32)
y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)

# 创建DataLoader
train_data = TensorDataset(X_scaled, y)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

# 实例化模型并移动到GPU
model = MLP().to(device)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 训练模型
num_epochs = 1000
train_losses = []
for epoch in range(num_epochs):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    print(f'Epoch {epoch + 1}, Loss: {loss.item()}')

# 绘制损失曲线
plt.plot(train_losses)
plt.title('Training Loss Curve')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.show()

# 反演预测并计算指标
model.eval()
with torch.no_grad():
    inversion_predictions = model(X_scaled.to(device)).cpu()
    r2 = r2_score(y, inversion_predictions)
    mse = mean_squared_error(y, inversion_predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, inversion_predictions)
    print(f'R^2 Score: {r2}')
    print(f'MSE: {mse}')
    print(f'RMSE: {rmse}')
    print(f'MAE: {mae}')

# 保存反演预测结果
inversion_results = pd.DataFrame({
    'DOH': y.view(-1).numpy(),
    'MLP': inversion_predictions.view(-1).numpy()
})
inversion_results.to_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASYP\MLP_AS_YP.xlsx', index=False)
print("反演结果已保存到 MLP_AS_YP.xlsx")

# 绘制真实值与预测值差异图
plt.scatter(y, inversion_predictions, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Prediction vs True Value')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)
plt.show()

# 保存模型
joblib.dump(model, 'mlp_AS.joblib')
print("Model saved as mlp_AS.joblib")
