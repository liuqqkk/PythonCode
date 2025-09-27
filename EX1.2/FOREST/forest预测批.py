import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import load

# Function to predict and save results for a single file
def predict_and_save(file_path, scaler_loaded, model_hgb, model_rfb):
    # Load new data
    new_data = pd.read_excel(file_path)

    # Preprocess new data
    X_new = new_data.iloc[:, 1:]  # Assuming the first column is not a feature
    X_new_to_standardize = X_new.iloc[:, :7]  # Assuming columns to standardize
    X_new_not_to_standardize = X_new.iloc[:, 7:]  # Assuming columns not to standardize

    # Standardize the data using loaded scaler
    X_new_std = scaler_loaded.transform(X_new_to_standardize)

    # Merge standardized and non-standardized data
    X_new_processed = np.hstack((X_new_std, X_new_not_to_standardize))

    # Predict using loaded models
    predictions_hgb = model_hgb.predict(X_new_processed)
    predictions_rfb = model_rfb.predict(X_new_processed)

    # Output predictions
    predictions_df = pd.DataFrame({
        "hgb": predictions_hgb,
        "rfb": predictions_rfb
    })

    # Extract date from file name
    date = os.path.basename(file_path)[3:11]  # Extracting the date part from input filename

    # Save predictions to Excel file
    output_filename = 'forest' + date + '.xlsx'  # Modify output filename as needed
    output_folder = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/'  # Replace 'output_folder_path' with your desired folder
    output_path = os.path.join(output_folder, output_filename)
    predictions_df.to_excel(output_path, index=False)

# Load scaler and models
scaler_loaded = load('scaler_forest.joblib')
model_hgb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/FOREST/hist_gradient_boosting_best.joblib')
model_rfb = load('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/论文/FOREST/random_forest_best.joblib')

# Directory containing input Excel files
input_folder = 'F:/AAAocean/a_daima/NET/NSGA2_BP/fanyan/PY/月平均/data/'

# Iterate through all Excel files in the directory
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx') and file_name.startswith('ALL'):
        file_path = os.path.join(input_folder, file_name)
        predict_and_save(file_path, scaler_loaded, model_hgb, model_rfb)
