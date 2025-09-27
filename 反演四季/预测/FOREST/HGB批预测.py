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
scaler_Y = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\scaler_HGB_US.joblib')

# 加载模型
HGB_X = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值X\FOREST\hist_gradient_boosting_best_US.joblib')
HGB_Y = load(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\FOREST\hist_gradient_boosting_best_US.joblib')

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
        reference_HGB = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

        # 预处理新数据
        X_X = data_X.iloc[:, 1:]  # 假设第一列不是特征
        X_Y = data_Y.iloc[:, 1:]  # 假设第一列不是特征

        # 标准化
        X_X_std = scaler_X.transform(X_X)
        X_Y_std = scaler_Y.transform(X_Y)

        # 预测
        predictions_HGB_X = HGB_X.predict(X_X_std)
        predictions_HGB_Y = HGB_Y.predict(X_Y_std)
        predictions_HGB = predictions_HGB_X + predictions_HGB_Y

        # 转换为 DataFrame
        predictions_HGB = pd.DataFrame({"DOH": predictions_HGB})
        predictions_HGB_X = pd.DataFrame({"HGB": predictions_HGB_X})
        predictions_HGB_Y = pd.DataFrame({"HGB": predictions_HGB_Y})

        # 合并预测结果与参考数据
        combined_HGB = pd.concat([predictions_HGB, reference_HGB], axis=1)

        # 保存结果
        output_combined_path = os.path.join(output_folder_path, f"{file_name.split('.')[0]}_HGB.xlsx")
        output_X_path = os.path.join(output_folder_path, 'X', f"{file_name.split('.')[0]}_HGB.xlsx")
        output_Y_path = os.path.join(output_folder_path, 'Y', f"{file_name.split('.')[0]}_HGB.xlsx")

        combined_HGB.to_excel(output_combined_path, index=False)
        predictions_HGB_X.to_excel(output_X_path, index=False)
        predictions_HGB_Y.to_excel(output_Y_path, index=False)

print("批量处理完成！")
