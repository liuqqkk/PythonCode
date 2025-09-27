import numpy as np
import xarray as xr
import pandas as pd

# 读取 NetCDF 文件
file_path = 'F:/Data/WIND_NEW/CCMP_Wind_Analysis_20230501_V03.1_L4.nc'
ds = xr.open_dataset(file_path)

# 提取原有变量
latitude = ds['latitude'].values
longitude = ds['longitude'].values
time_raw = ds['time'].values[0]  # 只取第一个时间点

# 将时间转换为 pandas 的 datetime 格式
time_dt = pd.to_datetime(str(time_raw))

# 计算从 0000 年 1 月 1 日到当前日期的天数
reference_date = pd.Timestamp('0000-01-01')
days_since_0000 = (time_dt - reference_date).days

# 空气密度
rho_a = 1.225  # kg/m³

# 计算阻力系数 C_d，使用经验公式
def calculate_Cd(U):
    """计算阻力系数"""
    if U < 11:
        return 1.1e-3
    else:
        return 0.49e-3 + 0.065e-3 * U

# 提取风速并计算风应力
ws = ds['ws'].isel(time=0).values  # 风速 (m/s)，只取第一个时间点对应的风速

# 向量化阻力系数计算
Cd = np.vectorize(calculate_Cd)(ws)

# 计算风应力 τ = ρa * Cd * U^2
wind_stress = rho_a * Cd * (ws ** 2)

# 创建新的 xarray 数据集，包含原有变量和计算出的风应力
wind_stress_ds = xr.Dataset({
    'latitude': (['latitude'], latitude),
    'longitude': (['longitude'], longitude),
    'days_since_0000': days_since_0000,  # 保存天数
    'wind_speed': (['latitude', 'longitude'], ws),
    'wind_stress': (['latitude', 'longitude'], wind_stress)
})

# 设置变量属性（可选）
wind_stress_ds['wind_speed'].attrs['units'] = 'm s-1'
wind_stress_ds['wind_speed'].attrs['long_name'] = '10-meter wind speed'
wind_stress_ds['wind_stress'].attrs['units'] = 'N m-2'
wind_stress_ds['wind_stress'].attrs['long_name'] = '10-meter wind stress'
wind_stress_ds['days_since_0000'].attrs['long_name'] = 'Days since 0000-01-01'

# 保存为新的 NetCDF 文件
output_file = r'F:\Data\WIND_NEW\wind_stress_first_time.nc'
wind_stress_ds.to_netcdf(output_file)

print(f"风应力数据已保存到 {output_file}")
