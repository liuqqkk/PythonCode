import pandas as pd
import os

# 输入和输出文件夹路径
input_folder = r'F:\Data\ARGO\us2\argo_data\DOH'
output_folder = r'F:\Data\ARGO\us2\argo_data\DOH1'

# 如果输出文件夹不存在，则创建
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历文件夹中的所有Excel文件
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx'):
        file_path = os.path.join(input_folder, file_name)

        # 读取Excel文件
        df = pd.read_excel(file_path)

        # 按time_str分组并取DOH63_dep的最小值
        df_min = df.groupby('time_str').apply(lambda x: x.loc[x['DOH63_dep'].idxmin()])

        # 重置索引，确保数据整洁
        df_min.reset_index(drop=True, inplace=True)

        # 保存处理后的数据到输出文件夹
        output_file_path = os.path.join(output_folder, file_name)
        df_min.to_excel(output_file_path, index=False)

        print(f"Processed file saved as: {output_file_path}")
