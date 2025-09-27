import os
import pandas as pd
import numpy as np
import xarray as xr

# 设置输入 Excel 文件所在的文件夹路径
excel_folder_path = r'E:\AOcean\a_daima\Predict_US\predict_all\fanyan\scaler_log'
# 设置输出 NetCDF 文件的文件夹路径
nc_folder_path = r'E:\AOcean\a_daima\Predict_US\predict_all\NC\scaler_log'

# 确保输出文件夹存在，如果不存在则创建
os.makedirs(nc_folder_path, exist_ok=True)

# 遍历文件夹中的所有 Excel 文件
for excel_file_name in os.listdir(excel_folder_path):
    if excel_file_name.endswith('.xlsx') or excel_file_name.endswith('.xls'):
        # 构建完整的 Excel 文件路径
        excel_file_path = os.path.join(excel_folder_path, excel_file_name)

        # 读取 Excel 文件
        df = pd.read_excel(excel_file_path)

        # 获取经纬度的唯一值并排序
        unique_lat = np.unique(df['lat'])
        unique_lon = np.unique(df['lon'])

        # 初始化 xarray 数据集
        ds = xr.Dataset()

        # 为每个变量创建二维数组并添加到数据集
        for var in df.columns.drop(['lat', 'lon']):
            # 使用 pivot 来重构数据为二维格式，索引为纬度，列为经度
            data_2d = df.pivot(index='lat', columns='lon', values=var).to_numpy()
            # 将数据添加到数据集中，注意维度顺序
            ds[var] = (('lat', 'lon'), data_2d)

        # 为数据集添加经纬度坐标
        ds = ds.assign_coords(lat=('lat', unique_lat), lon=('lon', unique_lon))

        # 构建输出 NetCDF 文件路径
        nc_file_name = excel_file_name.replace('.xlsx', '.nc').replace('.xls', '.nc')
        nc_file_path = os.path.join(nc_folder_path, nc_file_name)

        # 保存为 NetCDF 文件
        ds.to_netcdf(nc_file_path)

        # 输出保存的路径，确认文件已被保存
        print(f"NetCDF file saved to: {nc_file_path}")
