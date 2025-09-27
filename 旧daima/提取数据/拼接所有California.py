import pandas as pd
import os

# 设置文件夹路径
folder_path = r'F:\AAAocean\a_daima\Predict_AS\predict_all'
output_folder = r'F:\AAAocean\a_daima\Predict_AS\predict_all\ALL'

# 定义年份和月份范围
start_year = 2011
end_year = 2021
start_month = 9  # 从9月开始

# 遍历年份和月份
for year in range(start_year, end_year + 1):
    # 定义月份的起点：2011年从9月开始，其他年份从1月开始
    start_m = start_month if year == 2011 else 1
    end_m = 12  # 结束年份2021年到12月

    for month in range(start_m, end_m + 1):
        # 将月份格式化为两位数
        month_str = f'{month:02d}'

        # 创建一个新的DataFrame
        df_new = pd.DataFrame()

        # 获取行数（从latlon文件获取）
        row_count = len(pd.read_excel(os.path.join(folder_path, 'latlon.xlsx')).index)

        # 第1列：填充为"doh"在第1行，其余填充为0
        df_new['doh'] = [0] * row_count

        # 定义文件路径
        files = {
            'chl': os.path.join(folder_path, 'CHL', f'CHL_{year}{month_str}.xlsx'),
            'sst': os.path.join(folder_path, 'SST', 'M', f'SST_{year}{month_str}.xlsx'),
            'sss': os.path.join(folder_path, 'SSS', 'NASA', f'NASA_{year}-{month_str}.xlsx'),
            'sla': os.path.join(folder_path, 'SLA', 'M', f'SLA_{year}_M{month_str}.xlsx'),
            'windspeed': os.path.join(folder_path, 'WIND', 'M', f'WS_{year}{month_str}.xlsx'),
            'windstress': os.path.join(folder_path, 'WIND', 'M', f'WS_{year}{month_str}.xlsx'),
            'latlon1': os.path.join(folder_path, 'latlon.xlsx'),
            'latlon2': os.path.join(folder_path, 'latlon.xlsx')
        }

        # 读取并插入数据，如果文件不存在则跳过该月
        try:
            df_new.insert(1, 'chl', pd.read_excel(files['chl'], usecols=[2]))
            df_new.insert(2, 'sst', pd.read_excel(files['sst'], usecols=[2]))
            df_new.insert(3, 'sss', pd.read_excel(files['sss'], usecols=[2]))
            df_new.insert(4, 'sla', pd.read_excel(files['sla'], usecols=[2]))
            df_new.insert(5, 'windspeed', pd.read_excel(files['windspeed'], usecols=['wsp']))
            df_new.insert(6, 'windstress', pd.read_excel(files['windstress'], usecols=['wst']))
            df_new.insert(7, 'lat', pd.read_excel(files['latlon1'], usecols=[1]))
            df_new.insert(8, 'lon', pd.read_excel(files['latlon2'], usecols=[0]))
        except FileNotFoundError as e:
            print(f"数据文件缺失，跳过 {year}{month_str}: {e}")
            continue

        # 新文件名
        output_filename = f'DOHAS{year}{month_str}.xlsx'
        output_path = os.path.join(output_folder, output_filename)

        # 将结果保存到一个新的Excel文件中
        df_new.to_excel(output_path, index=False)

        print(f"数据已成功保存到 {output_path}")

        # 清理 DataFrame，以释放内存
        del df_new
