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
random.seed(seed)# 为Python的random模块设置种子。
numpy.random.seed(seed) # 为numpy库设置种子。
torch.manual_seed(seed) # 为torch库设置种子。
torch.cuda.manual_seed(seed) # 为CUDA设置种子，影响在GPU上进行的计算。
torch.cuda.manual_seed_all(seed) # 为所有CUDA设备设置种子。
torch.backends.cudnn.deterministic = True # 使得CUDA的卷积操作确定性。
torch.backends.cudnn.benchmark = False # 关闭自动寻找最优操作的过程，增加计算的确定性。
os.environ['PYTHONHASHSEED'] = str(seed)# 设置环境变量PYTHONHASHSEED的值为seed，影响Python哈希算法的随机性。


# 构建神经网络模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        # Embedding layers
        self.embeddings = nn.ModuleList([
            nn.Embedding(5, 3),  # for lat_bins
            nn.Embedding(5, 3),  # for lon_bins
            nn.Embedding(5, 3),  # for sla_bins
            nn.Embedding(4, 2),  # for chl_bins
            nn.Embedding(5, 3)  # for sst_bins
        ])
        total_embedding_dims = 3 + 3 + 3 + 2 + 3  # Sum of embedding dimensions
        total_input_dims = 8 + total_embedding_dims  # Original features + embedding dimensions
        self.layers = nn.Sequential(
            nn.Linear(total_input_dims, 190),  # 输入特征维度为8（第二列到第九列）
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(190, 95),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(95, 19),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(19, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, 1)  # 输出维度为1，回归任务
        )

    def forward(self, x, embedding_inputs):
        # Apply embeddings to each input tensor and concatenate them with original input features
        embedded_outputs = [emb(inp) for emb, inp in zip(self.embeddings, embedding_inputs)]
        embedded_tensor = torch.cat(embedded_outputs, dim=1)  # Concatenate embeddings along feature dimension
        x = torch.cat([x, embedded_tensor], dim=1)  # Concatenate original features with embeddings
        return self.layers(x)


# 加载数据
df = pd.read_csv('Modified_NO_EPV.csv')  # 替换'your_data.csv'为你的文件路径
X = df.iloc[:, 1:9].values  # 特征列
embedding_columns = [df[col].values for col in ['lat_bins', 'lon_bins', 'sla_bins', 'chl_bins', 'sst_bins']]  # Embedding列
y = df.iloc[:, 0].values  # 目标列

# 分割数据集
X_train, X_test, embedding_train, embedding_test, y_train, y_test = train_test_split(
    X, list(zip(*embedding_columns)), y, test_size=0.3, random_state=1129
)
# 转换为Tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
embedding_train = [torch.tensor(items, dtype=torch.long) for items in zip(*embedding_train)]
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
embedding_test = [torch.tensor(items, dtype=torch.long) for items in zip(*embedding_test)]
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 创建DataLoader
train_data = TensorDataset(X_train, y_train,*embedding_train)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

# 实例化模型并移动到GPU
model = MLP().to(device)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.06)

# 训练模型
num_epochs = 130
train_losses = []
for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:
        data, target = batch[0].to(device), batch[1].to(device)
        embedding_data = [item.to(device) for item in batch[2:]]
        optimizer.zero_grad()
        output = model(data, embedding_data)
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
    # 准备测试数据
    test_features = X_test.to(device)  # 主特征数据
    test_embeddings = [item.to(device) for item in embedding_test]  # 所有嵌入数据

    # 正确的模型调用
    predictions = model(test_features, test_embeddings).cpu()
    r2 = r2_score(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    print(f'R^2 Score: {r2}')
    print(f'MSE: {mse}')

# 绘制真实值与预测值差异图
plt.scatter(y_test, predictions, alpha=0.5)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Prediction vs True Value')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)
plt.show()
