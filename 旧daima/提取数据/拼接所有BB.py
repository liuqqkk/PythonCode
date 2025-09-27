import pandas as pd
import os

# 设置文件夹路径
folder_path = r'F:\AAAocean\a_daima\Predict_BB\predict_all'
output_folder = r'F:\AAAocean\a_daima\Predict_BB\predict_all\ALL\D'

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

        # 获取行数（从latlon文件获取）
        row_count = len(pd.read_excel(os.path.join(folder_path, 'latlon.xlsx')).index)

        # 定义文件路径模板
        files = {
            'chl': os.path.join(folder_path, 'CHL', f'CHL_{year}{month_str}.xlsx'),
            'sst': os.path.join(folder_path, 'SST', 'D', f'SST_{year}{month_str}.xlsx'),
            'sss': os.path.join(folder_path, 'SSS', 'SMAP', 'D', f'SMAP_{year}{month_str}.xlsx'),
            'sla': os.path.join(folder_path, 'SLA', 'D', f'SLA_{year}{month_str}.xlsx'),
            'windspeed': os.path.join(folder_path, 'WIND', 'DAY', f'WS_{year}{month_str}.xlsx'),
            'windstress': os.path.join(folder_path, 'WIND', 'DAY', f'WS_{year}{month_str}.xlsx'),
            'latlon1': os.path.join(folder_path, 'latlon.xlsx'),
            'latlon2': os.path.join(folder_path, 'latlon.xlsx')
        }

        # 读取chl数据，每月读取一次
        chl_data = None
        if os.path.exists(files['chl']):
            chl_data = pd.read_excel(files['chl'], usecols=[2]).iloc[0, 0]

        # 每个月的文件处理
        try:
            for day in range(1, 32):  # 假设一个月最多31天
                day_str = f'{day:02d}'  # 格式化为两位数

                # 构造文件路径（使用日期格式）
                day_files = {
                    'sst': os.path.join(folder_path, 'SST', 'D', f'SST_{year}{month_str}{day_str}.xlsx'),
                    'sss': os.path.join(folder_path, 'SSS', 'SMAP', 'D', f'SMAP_{year}{month_str}{day_str}.xlsx'),
                    'sla': os.path.join(folder_path, 'SLA', 'D', f'SLA_{year}{month_str}{day_str}.xlsx'),
                    'windspeed': os.path.join(folder_path, 'WIND', 'DAY', f'WS_{year}{month_str}{day_str}.xlsx'),
                    'windstress': os.path.join(folder_path, 'WIND', 'DAY', f'WS_{year}{month_str}{day_str}.xlsx'),
                }

                # 每一天的数据拼接
                try:
                    # 创建一个新的 DataFrame
                    df_all_days = pd.DataFrame()

                    # 将 chl 数据填充到整个月的 DataFrame 中
                    if chl_data is not None:
                        df_all_days['chl'] = [chl_data] * row_count  # 使用当月的 chl 数据

                    # 读取其他日数据
                    sst_data = pd.read_excel(day_files['sst'], usecols=[2]) if os.path.exists(day_files['sst']) else None
                    sss_data = pd.read_excel(day_files['sss'], usecols=[2]) if os.path.exists(day_files['sss']) else None
                    sla_data = pd.read_excel(day_files['sla'], usecols=[2]) if os.path.exists(day_files['sla']) else None
                    windspeed_data = pd.read_excel(day_files['windspeed'], usecols=['wsp']) if os.path.exists(day_files['windspeed']) else None
                    windstress_data = pd.read_excel(day_files['windstress'], usecols=['wst']) if os.path.exists(day_files['windstress']) else None

                    # 将其他日数据添加到 DataFrame 中
                    if sst_data is not None:
                        df_all_days['sst'] = sst_data
                    if sss_data is not None:
                        df_all_days['sss'] = sss_data
                    if sla_data is not None:
                        df_all_days['sla'] = sla_data
                    if windspeed_data is not None:
                        df_all_days['windspeed'] = windspeed_data
                    if windstress_data is not None:
                        df_all_days['windstress'] = windstress_data

                    # 添加 lat 和 lon 数据
                    lat_data = pd.read_excel(files['latlon1'], usecols=[1]) if os.path.exists(files['latlon1']) else None
                    lon_data = pd.read_excel(files['latlon2'], usecols=[0]) if os.path.exists(files['latlon2']) else None
                    if lat_data is not None and lon_data is not None:
                        df_all_days['lat'] = lat_data
                        df_all_days['lon'] = lon_data

                    # 第1列：填充为"doh"在第1行，其余填充为0
                    df_all_days['doh'] = ['doh'] + [0] * (row_count - 1)

                    # 新文件名（保存为每一天的文件）
                    output_filename = f'DOHBB_{year}{month_str}{day_str}.xlsx'
                    output_path = os.path.join(output_folder, output_filename)

                    # 将结果保存到一个新的Excel文件中
                    df_all_days.to_excel(output_path, index=False)

                    print(f"数据已成功保存到 {output_path}")

                    # 清理 DataFrame，以释放内存
                    del df_all_days
                except FileNotFoundError as e:
                    print(f"文件缺失：{e}, 跳过 {year}{month_str}-{day_str}")
                    continue

        except Exception as e:
            print(f"处理 {year}{month_str} 数据时发生错误: {e}")
