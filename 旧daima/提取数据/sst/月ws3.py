import os
import pandas as pd

# 定义文件夹路径
folder_path = 'F:/AAAocean/a_daima/Predict_AS/predict_all/WIND/DAY'
# 定义保存结果的文件夹
output_folder = 'F:/AAAocean/a_daima/Predict_AS/predict_all/WIND/M'

# 创建保存结果的文件夹（如果不存在的话）
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 初始化一个字典，用于存储每个月的数据
monthly_data = {}

# 遍历文件夹中的所有文件
for filename in os.listdir(folder_path):
    if filename.startswith('WS_') and filename.endswith('.xlsx'):
        # 从文件名中提取年月信息
        date_str = filename[3:11]  # WS_20240913 -> 20240913
        year_month = date_str[:6]  # 提取前6位，得到 YYYYMM 格式 -> 202409

        # 读取Excel文件
        file_path = os.path.join(folder_path, filename)
        data = pd.read_excel(file_path)

        # 如果该月还没有数据，初始化一个列表
        if year_month not in monthly_data:
            monthly_data[year_month] = []

        # 将该文件的数据添加到对应月份的数据列表中
        monthly_data[year_month].append(data)

# 对每个月的数据进行平均处理并保存
for year_month, data_list in monthly_data.items():
    # 合并该月的所有数据
    combined_data = pd.concat(data_list, ignore_index=True)

    # 对 wsp 和 wst 列进行平均，按 lon 和 lat 分组
    monthly_avg = combined_data.groupby(['lon', 'lat'], as_index=False)[['wsp', 'wst']].mean()

    # 保存结果到新的Excel文件
    output_file_path = os.path.join(output_folder, f'WS_{year_month}.xlsx')
    monthly_avg.to_excel(output_file_path, index=False)

    print(f'文件 {output_file_path} 已保存！')
