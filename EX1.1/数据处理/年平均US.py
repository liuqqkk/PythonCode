import os
import pandas as pd

# 定义文件夹路径
folder_path = R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\ALL_M_P3'
# 定义保存结果的文件夹
output_folder = R'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\ALL_Y_P3'

# 创建保存结果的文件夹（如果不存在的话）
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 初始化一个字典，用于存储每个年的数据
year_data = {}

# 遍历文件夹中的所有文件
for filename in os.listdir(folder_path):
    if filename.startswith('DOHUS') and filename.endswith('.xlsx'):
        # 从文件名中提取年月信息
        date_str = filename[5:11]  # 假设文件名格式为 DOHYYYYMM
        year = date_str[:4]  # 提取前4位，得到 YYYY 格式 -> 2024

        # 读取Excel文件
        file_path = os.path.join(folder_path, filename)
        data = pd.read_excel(file_path)

        # 添加年份列到数据中
        data['year'] = year

        # 如果该年还没有数据，初始化一个列表
        if year not in year_data:
            year_data[year] = []

        # 将该文件的数据添加到对应年份的列表中
        year_data[year].append(data)

# 对每个年的数据进行平均处理并保存
for year, data_list in year_data.items():
    # 合并该年的所有数据
    combined_data = pd.concat(data_list, ignore_index=True)

    # 按年、经纬度分组并计算每组的平均值
    yearly_avg = combined_data.groupby(['year', 'lon', 'lat'], as_index=False).mean()

    # 保存结果到新的Excel文件
    output_file_path = os.path.join(output_folder, f'DOHUS{year}.xlsx')
    yearly_avg.to_excel(output_file_path, index=False)

    print(f'文件 {output_file_path} 已保存！')
