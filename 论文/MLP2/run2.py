import os
import torch
import random
import numpy
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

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
df = pd.read_csv('data1.csv')  # 替换'your_data.csv'为你的文件路径
X = df.iloc[:, 1:].values  # 特征列
y = df.iloc[:, 0].values  # 目标列

# 分割数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1129)

# 转换为Tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 创建DataLoader
train_data = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

# 实例化模型并移动到GPU
model = MLP().to(device)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 训练模型
num_epochs = 5000
train_losses = []
best_r2 = -float('inf')  # 初始化最佳R²分数为负无穷
best_model_state = None  # 用于保存最佳模型状态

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

    # 计算验证集上的R²分数
    model.eval()
    with torch.no_grad():
        predictions = model(X_test.to(device)).cpu()
        r2 = r2_score(y_test, predictions)

    print(f'Epoch {epoch + 1}, Loss: {loss.item()}, R^2 Score: {r2}')

    # 如果当前R²分数优于最佳R²分数，则保存当前模型状态
    if r2 > best_r2:
        best_r2 = r2
        best_model_state = model.state_dict()

    # 如果连续5个epoch中R²分数都没有提高，则停止训练
    if epoch > 300 and all(r2 <= score for score in train_losses[-5:]):
        print("Early stopping as R² score did not improve in the last 5 epochs.")
        break

# 加载最佳模型状态
if best_model_state is not None:
    model.load_state_dict(best_model_state)

# 绘制损失曲线
plt.plot(train_losses)
plt.title('Training Loss Curve')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.show()

# 计算并输出最终R²分数和MSE
model.eval()
with torch.no_grad():
    predictions = model(X_test.to(device)).cpu()
    r2 = r2_score(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    print(f'Final R^2 Score: {r2}')
    print(f'Final MSE: {mse}')
