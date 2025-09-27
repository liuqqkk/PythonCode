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
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 设置一个随机种子以确保实验的可重复性。这意味着随机数生成器将产生相同的随机数序列。
seed = 1129
random.seed(seed)  # 为Python的random模块设置种子。
numpy.random.seed(seed)  # 为numpy库设置种子。
torch.manual_seed(seed)  # 为torch库设置种子。
torch.cuda.manual_seed(seed)  # 为CUDA设置种子，影响在GPU上进行的计算。
torch.cuda.manual_seed_all(seed)  # 为所有CUDA设备设置种子。
torch.backends.cudnn.deterministic = True  # 使得CUDA的卷积操作确定性。
torch.backends.cudnn.benchmark = False  # 关闭自动寻找最优操作的过程，增加计算的确定性。
os.environ['PYTHONHASHSEED'] = str(seed)  # 设置环境变量PYTHONHASHSEED的值为seed，影响Python哈希算法的随机性。

# 构建神经网络模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, 195),  # 输入特征维度为8（第二列到第九列）
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(195, 90),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(90, 19),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(19, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, 1)  # 输出维度为1，回归任务
        )

    def forward(self, x):
        return self.layers(x)


# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文New/ARGO_US.xlsx')  # 替换'your_data.csv'为你的文件路径

# 分割数据集
# 获取总样本数并计算分界点索引
total_samples = len(data)
split_index = int(0.8 * total_samples)

# 手动划分训练集和测试集
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]

# 分离特征和目标
X_train = train_data.iloc[:, 1:]
y_train = train_data.iloc[:, 0]
X_test = test_data.iloc[:, 1:]
y_test = test_data.iloc[:, 0]

# 标准化处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 训练集标准化
X_test_scaled = scaler.transform(X_test)        # 测试集标准化，使用训练集的参数

# 转换为Tensor
# 将DataFrame分别转换为特征和目标张量
X_train_scaled = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_scaled = torch.tensor(X_test_scaled, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# 创建DataLoader
train_data = TensorDataset(X_train_scaled, y_train)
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

# 预测并计算指标
model.eval()
with torch.no_grad():
    predictions = model(X_test_scaled.to(device)).cpu()
    r2 = r2_score(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    print(f'R^2 Score: {r2}')
    print(f'MSE: {mse}')
    print(f'RMSE: {rmse}')
    print(f'MAE: {mae}')

# 绘制真实值与预测值差异图
plt.scatter(y_test, predictions, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Prediction vs True Value')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=4)  # 修改这一行
plt.show()

joblib.dump(model, 'mlp_US.joblib')
print("Model saved as mlp_US.joblib")
