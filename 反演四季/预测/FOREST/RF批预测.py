import os
import pandas as pd
from joblib import load

# 文件夹路径
X_folder_path = r'F:\AAAocean\a_daima\Predict_US\predict_all\ALL\X'
Y_folder_path = r'F:\AAAocean\a_daima\Predict_US\predict_all\ALL\Y'
reference_folder_path = r'F:\AAAocean\a_daima\Predict_US\predict_all\ALL'
output_folder_path = r'F:\AAAocean\a_daima\Predict_US\predict_all\fanyan'

# 创建输出文件夹和子文件夹（如果不存在）
os.makedirs(os.path.join(output_folder_path, 'X'), exist_ok=True)
os.makedirs(os.path.join(output_folder_path, 'Y'), exist_ok=True)

# 加载标准化对象
scaler_X = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\FOREST\scaler_US.joblib')
scaler_Y = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\scaler_RF_US.joblib')

# 加载模型
RF_X = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\FOREST\random_forest_best_US.joblib')
RF_Y = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\random_forest_best_US.joblib')

# 遍历X文件夹中的每个文件
for file_name in os.listdir(X_folder_path):
    if file_name.endswith('.xlsx'):
        # 构造文件路径
        x_file_path = os.path.join(X_folder_path, file_name)
        y_file_path = os.path.join(Y_folder_path, file_name)
        reference_file_path = os.path.join(reference_folder_path, file_name)

        # 读取数据
        data_X = pd.read_excel(x_file_path)
        data_Y = pd.read_excel(y_file_path)
        reference_df = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

        # 预处理新数据
        X_X = data_X.iloc[:, 1:]  # 假设第一列不是特征
        X_Y = data_Y.iloc[:, 1:]  # 假设第一列不是特征

        # 标准化
        X_X_std = scaler_X.transform(X_X)
        X_Y_std = scaler_Y.transform(X_Y)

        # 预测
        predictions_RF_X = RF_X.predict(X_X_std)
        predictions_RF_Y = RF_Y.predict(X_Y_std)
        predictions_RF = predictions_RF_X + predictions_RF_Y

        # 转换为 DataFrame
        predictions_RF = pd.DataFrame({"DOH": predictions_RF})
        predictions_RF_X = pd.DataFrame({"RF": predictions_RF_X})
        predictions_RF_Y = pd.DataFrame({"RF": predictions_RF_Y})

        # 合并预测结果与参考数据
        combined_df = pd.concat([predictions_RF, reference_df], axis=1)

        # 保存结果
        output_combined_path = os.path.join(output_folder_path, f"{file_name.split('.')[0]}_RF.xlsx")
        output_X_path = os.path.join(output_folder_path, 'X', f"{file_name.split('.')[0]}_RF.xlsx")
        output_Y_path = os.path.join(output_folder_path, 'Y', f"{file_name.split('.')[0]}_RF.xlsx")

        combined_df.to_excel(output_combined_path, index=False)
        predictions_RF_X.to_excel(output_X_path, index=False)
        predictions_RF_Y.to_excel(output_Y_path, index=False)

print("批量处理完成！")
