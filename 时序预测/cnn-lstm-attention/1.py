#D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/时序预测/cnn-lstm-attention/data1.csv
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
file_path = 'D:\PyCharm 2023.3.4\代码\pythonProject\.venv\代码\论文\XGboost\data3.csv'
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

train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=12, shuffle=False)


# Define the model
class CNN_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers):
        super(CNN_LSTM, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.1),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.1)
        )

        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, output_dim)


    def forward(self, x):
        x = x.unsqueeze(1)  # Add a channel dimension for CNN
        x = self.cnn(x)
        x = x.permute(0, 2, 1)  # Permute to match LSTM input format

        lstm_out, (hn, cn) = self.lstm(x)

        output = self.fc(lstm_out[:, -1, :])
        return output


# Parameters
input_dim = data.shape[1] - 1  # Number of features
hidden_dim = 128  # Hidden state dimension
output_dim = 1  # Output dimension
n_layers = 3  # Number of LSTM layers
learning_rate = 0.5
num_epochs = 100

# Model, loss function, and optimizer
model = CNN_LSTM(input_dim, hidden_dim, output_dim, n_layers)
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
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}, MSE: {mse}, R²: {r2}')

# Plotting the actual vs predicted values
plt.figure(figsize=(10, 6))
plt.plot(all_labels, label='Actual')
plt.plot(all_predictions, label='Predicted')
plt.xlabel('Sample')
plt.ylabel('Value')
plt.title('Actual vs Predicted Values')
plt.legend()
plt.show()
