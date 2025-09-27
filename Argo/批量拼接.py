import pandas as pd
import os

# 定义源文件夹路径和输出文件路径
folder_path = r'F:\Data\ARGO\AS\argo_data'  # 主文件夹路径
output_folder = r'F:\Data\ARGO\AS\argo_data\ALL'  # 结果保存文件夹路径

# 检查输出文件夹是否存在，如果不存在则创建
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历文件夹中的子文件夹
for sub_folder in os.listdir(folder_path):
    sub_folder_path = os.path.join(folder_path, sub_folder)

    # 只处理文件夹，不处理文件
    if os.path.isdir(sub_folder_path):
        try:
            # 定义文件路径
            file1 = os.path.join(sub_folder_path, 'DOH1', f'DOH_{sub_folder}.xlsx')
            file2 = os.path.join(sub_folder_path, 'CHL', f'CHL_{sub_folder}.xlsx')
            file3 = os.path.join(sub_folder_path, 'SST', f'SST_{sub_folder}_1.xlsx')
            file4 = os.path.join(sub_folder_path, 'SSS', f'SAL_{sub_folder}.xlsx')
            file5 = os.path.join(sub_folder_path, 'SLA', f'SLA_{sub_folder}.xlsx')
            file6 = os.path.join(sub_folder_path, 'WIND', 'WSP', f'WSP_{sub_folder}.xlsx')
            file7 = os.path.join(sub_folder_path, 'WIND', 'WST', f'WST_{sub_folder}.xlsx')

            # 读取文件中的指定列
            df1 = pd.read_excel(file1, usecols=['DOH63_dep', 'time_str'])
            df2 = pd.read_excel(file2, usecols=['CHL', 'time_str'])
            df3 = pd.read_excel(file3, usecols=['SST', 'time_str'])
            df4 = pd.read_excel(file4, usecols=['SAL', 'time_str'])
            df5 = pd.read_excel(file5, usecols=['time', 'lon', 'lat', 'SLA_RS'])
            df6 = pd.read_excel(file6, usecols=['time', 'wind_speed'])
            df7 = pd.read_excel(file7, usecols=['wind_stress'])

            # 获取最大行数，确保所有数据框行数一致
            max_rows = max(len(df1), len(df2), len(df3), len(df4), len(df5), len(df6), len(df7))

            # 使用 reindex 方法扩展较小的数据框，并填充 NaN 以达到相同的行数
            df1 = df1.reindex(range(max_rows))
            df2 = df2.reindex(range(max_rows))
            df3 = df3.reindex(range(max_rows))
            df4 = df4.reindex(range(max_rows))
            df5 = df5.reindex(range(max_rows))
            df6 = df6.reindex(range(max_rows))
            df7 = df7.reindex(range(max_rows))

            # 创建包含列名的 DataFrame
            columns = ['DOH', 'time_str', 'empty1', 'chl', 'time_str_2', 'empty2',
                       'sst', 'time_str_3', 'empty3', 'sss', 'time_str_4', 'empty4',
                       'time', 'lon', 'lat', 'sla', 'empty5', 'time_2', 'windspeed', 'windstress']

            # 创建一个足够大的空DataFrame来存放合并后的数据，并添加列名
            merged_df = pd.DataFrame(index=range(max_rows), columns=columns)

            # 插入数据，根据映射将每个文件的数据插入到指定的列
            merged_df.iloc[:, 0:2] = df1.values  # DOH 数据放在第1-2列
            merged_df.iloc[:, 3:5] = df2.values  # CHL 数据放在第4-5列
            merged_df.iloc[:, 6:8] = df3.values  # SST 数据放在第7-8列
            merged_df.iloc[:, 9:11] = df4.values  # SAL 数据放在第10-11列
            merged_df.iloc[:, 12:16] = df5.values  # SLA 数据放在第13-16列
            merged_df.iloc[:, 17:19] = df6.values  # wind_speed 数据放在第18-19列
            merged_df.iloc[:, 19] = df7['wind_stress'].values  # wind_stress 数据放在第20列

            # 生成输出文件路径
            output_file = os.path.join(output_folder, f'ALL_{sub_folder}.xlsx')

            # 保存合并后的数据到新的Excel文件，并保留列名
            merged_df.to_excel(output_file, index=False, header=True)

            print(f"数据已成功合并到 {output_file}")

        except Exception as e:
            print(f"处理文件夹 {sub_folder} 时出错: {e}")
