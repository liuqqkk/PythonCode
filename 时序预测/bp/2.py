import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Load the data
file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/时序预测/cnn-lstm-attention/data1.csv'
data = pd.read_csv(file_path)

# Standardize the input data
scaler = StandardScaler()
data.iloc[:, 1:] = scaler.fit_transform(data.iloc[:, 1:])


# Define the dataset class
class TimeSeriesDataset(Dataset):
    def __init__(self, data):
        self.labels = data.iloc[:, 0].values
        self.features = data.iloc[:, 1:].values

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx], dtype=torch.float32), torch.tensor(self.labels[idx],
                                                                                   dtype=torch.float32)


# Manually split the data into training and testing sets
total_samples = len(data)
split_index = int(0.8 * total_samples)
train_data = data.iloc[:split_index, :]
test_data = data.iloc[split_index:, :]

# Create dataset and dataloader
train_dataset = TimeSeriesDataset(train_data)
test_dataset = TimeSeriesDataset(test_data)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# Define the model
class FFNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FFNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out


# Parameters
input_dim = data.shape[1] - 1  # Number of features
hidden_dim = 128  # Hidden layer dimension
output_dim = 1  # Output dimension
learning_rate = 0.001
num_epochs = 100

# Model, loss function, and optimizer
model = FFNN(input_dim, hidden_dim, output_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs.squeeze(), labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}')

# Evaluation on test set
model.eval()
with torch.no_grad():
    all_labels = []
    all_predictions = []
    for inputs, labels in test_loader:
        outputs = model(inputs)
        all_labels.append(labels.numpy())
        all_predictions.append(outputs.squeeze().numpy())

    all_labels = np.concatenate(all_labels)
    all_predictions = np.concatenate(all_predictions)

    mse = mean_squared_error(all_labels, all_predictions)
    r2 = r2_score(all_labels, all_predictions)
    print(f'Test Set MSE: {mse}, R²: {r2}')

# Plotting the actual vs predicted values
plt.figure(figsize=(10, 5))
plt.plot(all_labels, label='Actual')
plt.plot(all_predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()
