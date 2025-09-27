import os
import numpy as np
import xarray as xr
from concurrent.futures import ProcessPoolExecutor

# 定义处理单个 nc 文件的函数
# 定义处理单个 nc 文件的函数
def process_nc_file(file_path, output_dir):
    try:
        # 读取 NetCDF 文件
        ds = xr.open_dataset(file_path)

        # 提取原有变量
        latitude = ds['latitude'].values
        longitude = ds['longitude'].values
        time = np.array([ds['time'].values[0]])  # 将第一个时间点转换为 1x1 数组
        ws = ds['ws'].values[0]  # 风速 (m/s)，对应第一个时间点的数据

        # 空气密度
        rho_a = 1.225  # kg/m³

        # 处理无效风速值，将 NaN 或 inf 替换为 0
        ws = np.nan_to_num(ws, nan=0.0, posinf=0.0, neginf=0.0)

        # 计算阻力系数 C_d，使用经验公式
        def calculate_Cd(U):
            """计算阻力系数"""
            if U < 11:
                return 1.1e-3
            else:
                return 0.49e-3 + 0.065e-3 * U

        # 向量化阻力系数计算
        Cd = np.vectorize(calculate_Cd)(ws)

        # 计算风应力 τ = ρa * Cd * |U| U
        wind_stress = rho_a * Cd * np.abs(ws) * ws

        # 创建新的 xarray 数据集，包含原有变量和计算出的风应力
        wind_stress_ds = xr.Dataset({
            'latitude': (['latitude'], latitude),
            'longitude': (['longitude'], longitude),
            'time': (['time'], time),  # 这里使用 1x1 的时间数组
            'wind_speed': (['time', 'latitude', 'longitude'], ws[np.newaxis, :, :]),  # 添加 time 维度
            'wind_stress': (['time', 'latitude', 'longitude'], wind_stress[np.newaxis, :, :])  # 添加 time 维度
        })

        # 生成输出文件名
        file_name = os.path.basename(file_path)
        date_part = file_name.split('_')[3]  # 提取日期部分
        output_file_name = f"CCMP_Wind_{date_part}.nc"  # 生成新的文件名
        output_file = os.path.join(output_dir, output_file_name)

        # 保存为新的 NetCDF 文件
        wind_stress_ds.to_netcdf(output_file)

        print(f"风应力数据已保存到 {output_file}")
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")


# 批量并行处理函数
def parallel_process_files(input_dir, output_dir, max_workers=8):  # 使用 8 个进程并行处理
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

        # 等待所有进程完成
        for future in futures:
            future.result()

if __name__ == '__main__':
    # 设置文件夹路
    input_dir = r'E:\AOcean\a_daima\Predict_US\predict_all\WIND\CCMP'  # 输入目录
    output_dir = r'E:\AOcean\a_daima\Predict_US\predict_all\WIND'  # 输出目录，确保输出目录存在

    # 并行处理
    parallel_process_files(input_dir, output_dir, max_workers=8)
