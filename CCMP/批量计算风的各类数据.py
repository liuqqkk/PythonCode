import os
import numpy as np
import xarray as xr
from concurrent.futures import ProcessPoolExecutor

# 定义处理单个 nc 文件的函数
def process_nc_file(file_path, output_dir):
    try:
        # 读取 NetCDF 文件
        ds = xr.open_dataset(file_path)

        # 提取原有变量
        latitude = ds['latitude'].values   # 1D数组，单位：度
        longitude = ds['longitude'].values   # 1D数组，单位：度
        time = np.array([ds['time'].values[0]])
        # 取前 4 个时间步长，求均值后 result shape 为 (nlat, nlon)
        ws = ds['ws'].isel(time=slice(0, 4)).mean(dim='time').values
        uwnd = ds['uwnd'].isel(time=slice(0, 4)).mean(dim='time').values  # 东向风速均值
        vwnd = ds['vwnd'].isel(time=slice(0, 4)).mean(dim='time').values  # 北向风速均值

        # 空气密度（用于计算风应力）
        rho_a = 1.225  # kg/m³

        # 处理无效风速值，将 NaN 或 inf 替换为 0
        ws = np.nan_to_num(ws, nan=0.0, posinf=0.0, neginf=0.0)
        uwnd = np.nan_to_num(uwnd, nan=0.0, posinf=0.0, neginf=0.0)
        vwnd = np.nan_to_num(vwnd, nan=0.0, posinf=0.0, neginf=0.0)

        # 计算阻力系数 C_d，使用经验公式
        def calculate_Cd(U):
            """计算阻力系数"""
            if U < 11:
                return 1.1e-3
            else:
                return 0.49e-3 + 0.065e-3 * U

        # 向量化阻力系数计算
        Cd_ws = np.vectorize(calculate_Cd)(ws)
        Cd_uwnd = np.vectorize(calculate_Cd)(uwnd)
        Cd_vwnd = np.vectorize(calculate_Cd)(vwnd)

        # 计算风应力 τ = ρa * Cd * |U| * U
        # ws 用于整体风速风应力计算; uwnd 和 vwnd 用于分量风应力
        wst = rho_a * Cd_ws * np.abs(ws) * ws
        uwst = rho_a * Cd_uwnd * np.abs(uwnd) * uwnd   # τ_x，东向风应力 (二维数组)
        vwst = rho_a * Cd_vwnd * np.abs(vwnd) * vwnd   # τ_y，北向风应力 (二维数组)

        # -------------------------------
        # 增加 EPV 计算（采用你提供的公式）
        # EPV = -[ d/dx( τ_y/(ρ0 f) ) - d/dy( τ_x/(ρ0 f) ) ]
        # -------------------------------

        # 固定海水密度（常数）
        rho0 = 1025  # kg/m³

        # 计算科氏力参数 f = 2 * Ω * sin(φ)
        Omega = 7.292e-5  # 地球自转角速度, rad/s
        # latitude 是 1D 数组，转换成弧度计算 f
        f_1d = 2 * Omega * np.sin(np.deg2rad(latitude))  # 1D 数组 (nlat,)
        # 将 f 扩展成二维场（沿经度方向复制）
        f_field = np.tile(f_1d[:, np.newaxis], (1, len(longitude)))  # (nlat, nlon)

        # 计算 A 分量： A_x = τ_x/(ρ0 f), A_y = τ_y/(ρ0 f)
        A_x = uwst / (rho0 * f_field)  # (nlat, nlon)
        A_y = vwst / (rho0 * f_field)  # (nlat, nlon)

        # -------------------------------
        # 空间梯度计算
        # -------------------------------
        # 地球半径
        R = 6371000  # m
        # 计算经纬度网格间隔（假设均匀），单位：度
        dlat_deg = np.gradient(latitude)[0]
        dlon_deg = np.gradient(longitude)[0]
        # 转换为弧度
        dlat = np.deg2rad(dlat_deg)
        dlon = np.deg2rad(dlon_deg)
        # 纬向距离 (沿 y方向)
        dy = dlat * R  # m
        # 经向距离 (沿 x方向)，采用全域平均纬度近似
        lat_mean = np.mean(latitude)
        dx = dlon * R * np.cos(np.deg2rad(lat_mean))  # m

        # 计算 A_y 对 x 的梯度和 A_x 对 y 的梯度
        # A_y 在经度方向 gradient axis=1, A_x 在纬度方向 gradient axis=0
        dA_y_dx = np.gradient(A_y, dx, axis=1)
        dA_x_dy = np.gradient(A_x, dy, axis=0)

        # 根据公式计算 EPV
        EPV_field = - (dA_y_dx - dA_x_dy)  # (nlat, nlon)
        # 增加一个时间维度以符合数据集格式
        EPV_field = EPV_field[np.newaxis, :, :]

        # -----------------------------------
        # 构造新的 xarray 数据集，包含原有变量、风应力和 EPV
        # -----------------------------------
        wind_stress_ds = xr.Dataset({
            'latitude': (['latitude'], latitude),
            'longitude': (['longitude'], longitude),
            'time': (['time'], time),  # 1×1 时间数组
            'wind_speed': (['time', 'latitude', 'longitude'], ws[np.newaxis, :, :]),
            'u_wind_speed': (['time', 'latitude', 'longitude'], uwnd[np.newaxis, :, :]),
            'v_wind_speed': (['time', 'latitude', 'longitude'], vwnd[np.newaxis, :, :]),
            'wind_stress': (['time', 'latitude', 'longitude'], wst[np.newaxis, :, :]),
            'u_wind_stress': (['time', 'latitude', 'longitude'], uwst[np.newaxis, :, :]),
            'v_wind_stress': (['time', 'latitude', 'longitude'], vwst[np.newaxis, :, :]),
            'EPV': (['time', 'latitude', 'longitude'], EPV_field)
        })

        # 生成输出文件名（根据文件名中日期部分构造）
        file_name = os.path.basename(file_path)
        date_part = file_name.split('_')[3]  # 根据实际情况调整分割方式
        output_file_name = f"CCMP_Wind_{date_part}.nc"
        output_file = os.path.join(output_dir, output_file_name)

        # 保存为新的 NetCDF 文件
        wind_stress_ds.to_netcdf(output_file)
        print(f"风应力数据及 EPV 已保存到 {output_file}")
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")

# 批量并行处理函数
def parallel_process_files(input_dir, output_dir, max_workers=8):
    # 获取文件夹中的所有 nc 文件
    files = [f for f in os.listdir(input_dir) if f.endswith(".nc")]
    # 创建输出文件夹（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 使用 ProcessPoolExecutor 进行并行处理
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for file_name in files:
            file_path = os.path.join(input_dir, file_name)
            futures.append(executor.submit(process_nc_file, file_path, output_dir))
        # 等待所有任务完成
        for future in futures:
            future.result()

if __name__ == '__main__':
    # 设置输入和输出目录
    input_dir = r'G:\Data\WIND_NEW\CCMP_WS\D'   # 输入目录
    output_dir = r'G:\Data\WIND_NEW\CCMP\DAY1'  # 输出目录

    # 并行处理
    parallel_process_files(input_dir, output_dir, max_workers=12)
