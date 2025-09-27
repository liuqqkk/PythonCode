import os
import pandas as pd

# 输入文件夹路径
input_folder = R"E:\AOcean\a_daima\Predict_US\predict_all\fanyan\ALL_M"
# 输出文件夹路径
output_folder = R"E:\AOcean\a_daima\Predict_US\predict_all\fanyan\ALL_M_P1"

# 创建输出文件夹（如果不存在）
os.makedirs(output_folder, exist_ok=True)

# 条件筛选
lat_min, lat_max = 5, 15
lon_min, lon_max = -150, -130

# 遍历输入文件夹中的所有 Excel 文件
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx'):
        file_path = os.path.join(input_folder, file_name)

        # 读取 Excel 文件
        df = pd.read_excel(file_path)

        # 筛选符合条件的数据
        filtered_df = df[(df['lat'] >= lat_min) & (df['lat'] <= lat_max) &
                         (df['lon'] >= lon_min) & (df['lon'] <= lon_max)]

        # 如果筛选后有数据，保存到输出文件夹
        if not filtered_df.empty:
            output_file_path = os.path.join(output_folder, file_name)
            filtered_df.to_excel(output_file_path, index=False)

print("数据筛选和保存完成！")
