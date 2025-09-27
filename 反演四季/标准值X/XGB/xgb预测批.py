import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# Function to predict and save results for a single file
def predict_and_save(file_path,  model_xgboost):
    # Load new data
    new_data = pd.read_excel(file_path)

    # Preprocess new data
    X_new = new_data.iloc[:, 1:]  # Assuming the first column is not a feature

    # Predict using loaded model
    predictions_xgboost = model_xgboost.predict(X_new)

    # Output predictions
    predictions_df = pd.DataFrame({
        "voting": predictions_xgboost
    })

    # Extract date from file name
    date = os.path.basename(file_path)[3:11]  # Extracting the date part from input filename

    # Save predictions to Excel file
    output_filename = 'xgboost' + date + '.xlsx'
    output_folder = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/'  # Replace 'output_folder_path' with your desired folder
    output_path = os.path.join(output_folder, output_filename)
    predictions_df.to_excel(output_path, index=False)

# Load scaler and model
model_xgboost = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/XGboost/xgboost.joblib')

# Directory containing input Excel files
input_folder = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/data/'

# Iterate through all Excel files in the directory
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx') and file_name.startswith('ALL'):
        file_path = os.path.join(input_folder, file_name)
        predict_and_save(file_path, model_xgboost)
