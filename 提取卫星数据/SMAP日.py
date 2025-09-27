import os
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from concurrent.futures import ThreadPoolExecutor

# 设置文件夹路径
nc_folder_path = r'F:\Data\SSS\8day_running'  # .nc 文件所在文件夹
excel_folder_path = r'F:\AAAocean\a_daima\Predict_BB'  # latlon.xlsx 文件所在文件夹
save_folder_path = r'F:\AAAocean\a_daima\Predict_BB\predict_all\SSS\SMAP\D'  # 保存新Excel文件的文件夹

# 读取经纬度数据
excel_file = os.path.join(excel_folder_path, 'latlon.xlsx')  # 指定latlon.xlsx的路径
lat_lon_data = pd.read_excel(excel_file)
latitudes = lat_lon_data['lat'].to_numpy()
longitudes = lat_lon_data['lon'].to_numpy()


# 定义处理函数
def process_nc_file(nc_file):
    # 读取NetCDF文件中的数据
    nc_path = os.path.join(nc_folder_path, nc_file)
    with Dataset(nc_path) as ds:
        nc_lat = ds.variables['lat'][:]
        nc_lon = ds.variables['lon'][:]
        chl_data = ds.variables['sss_smap'][:]

    # 初始化chl值数组
    chl_values = np.zeros(len(latitudes))

    # 查找最近的chl值
    for i in range(len(latitudes)):
        lat_idx = (np.abs(nc_lat - latitudes[i])).argmin()
        lon_idx = (np.abs(nc_lon - longitudes[i])).argmin()
        chl_values[i] = chl_data[lon_idx, lat_idx]

    # 将chl值添加到表格中
    lat_lon_data['sss'] = chl_values

    # 获取新的Excel文件名
    new_file_name = nc_file[30:38]  # 假设是固定格式
    new_excel_file = os.path.join(save_folder_path, f'SMAP_{new_file_name}.xlsx')

    # 保存更新后的数据为新的Excel文件
    lat_lon_data.to_excel(new_excel_file, index=False)


# 获取所有的 .nc 文件
nc_files = [f for f in os.listdir(nc_folder_path) if f.endswith('.nc')]

# 使用多线程处理每个 .nc 文件
with ThreadPoolExecutor() as executor:
    executor.map(process_nc_file, nc_files)

print("处理完成！")
