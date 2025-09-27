import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import StandardScaler

# Load the data
file_path = 'D:\PyCharm 2023.3.4\代码\pythonProject\.venv\代码\论文\XGboost\data3.csv'
data = pd.read_csv(file_path)

# Assume the first column is the target variable
target = data.iloc[:, 0]
features = data.iloc[:, 1:]

# Standardize the features
scaler = StandardScaler()
features = scaler.fit_transform(features)

# Split the data into training and testing sets
total_samples = len(data)
split_index = int(0.8 * total_samples)
train_target = target[:split_index]
test_target = target[split_index:]
train_features = features[:split_index, :]
test_features = features[split_index:, :]

# Fit the ARIMAX model
# order=(p, d, q) needs to be determined, here is an example with order=(5, 1, 0)
model = ARIMA(train_target, exog=train_features, order=(5, 1, 0))
model_fit = model.fit()

# Make predictions
predictions = model_fit.forecast(steps=len(test_target), exog=test_features)

# Calculate MSE and R²
mse = mean_squared_error(test_target, predictions)
r2 = r2_score(test_target, predictions)
print(f'Test Set MSE: {mse}, R²: {r2}')

# Plotting the actual vs predicted values
plt.figure(figsize=(10, 5))
plt.plot(test_target.reset_index(drop=True), label='Actual')
plt.plot(predictions, label='Predicted')
plt.title('Actual vs Predicted Values')
plt.xlabel('Sample Index')
plt.ylabel('Target Variable')
plt.legend()
plt.show()
