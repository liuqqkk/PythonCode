import pandas as pd
import glob
import re
import os

# --------------------------
# 1. 获取并排序所有文件
# --------------------------
folder_path = r'E:\AOcean\a_daima\Predict_US\predict_all\WIND\DAY'  # Excel 文件所在目录
file_pattern = os.path.join(folder_path, 'WIND_*.xlsx')
file_list = glob.glob(file_pattern)


# 定义一个函数用来从文件名中提取日期
def extract_date(file_path):
    basename = os.path.basename(file_path)
    match = re.search(r'WIND_(\d{8})\.xlsx', basename)
    if match:
        date_str = match.group(1)
        return pd.to_datetime(date_str, format='%Y%m%d')
    else:
        return pd.NaT


# 保留能成功提取日期的文件，并按日期排序
file_list = [f for f in file_list if pd.notna(extract_date(f))]
file_list.sort(key=lambda f: extract_date(f))

# --------------------------
# 2. 循环处理每个月的数据，逐月读取并保存
# --------------------------
current_month = None  # 用于记录当前处理的月份，格式“YYYYMM”
monthly_dataframes = []  # 用于存放当前月所有的 DataFrame

# 指定输出文件夹，若不存在则自动创建
output_folder = os.path.join(folder_path, r'E:\AOcean\a_daima\Predict_US\predict_all\WIND\M')
os.makedirs(output_folder, exist_ok=True)

for file_path in file_list:
    file_date = extract_date(file_path)
    # 提取月份字符串，格式为 "YYYYMM"
    file_month = file_date.strftime("%Y%m")

    # 如果当前还未设置月份，则将当前文件月份作为起始
    if current_month is None:
        current_month = file_month

    if file_month == current_month:
        # 读取当前文件数据并追加到当前月份列表中
        df_day = pd.read_excel(file_path)
        monthly_dataframes.append(df_day)
    else:
        # 处理上一个月份累计的数据
        if monthly_dataframes:
            # 合并当月所有数据
            df_month = pd.concat(monthly_dataframes, ignore_index=True)
            # 按 (lon, lat) 分组，对其它列取平均值
            agg_dict = {
                'wind_speed': 'mean',
                'u_wind_speed': 'mean',
                'v_wind_speed': 'mean',
                'wind_stress': 'mean',
                'u_wind_stress': 'mean',
                'v_wind_stress': 'mean',
                'epv': 'mean'
            }
            # 对 lon 和 lat 直接取第一条记录（假定每个网格位置数据相同）
            grouped = df_month.groupby(['lon', 'lat'], as_index=False).agg(agg_dict)
            # 调整列顺序，使输出表头和原始一致
            output_df = grouped[['lon', 'lat', 'wind_speed', 'u_wind_speed', 'v_wind_speed',
                                 'wind_stress', 'u_wind_stress', 'v_wind_stress', 'epv']]
            # 构造输出文件名，如 "WIND_200301.xlsx"
            output_file = os.path.join(output_folder, f'WIND_{current_month}.xlsx')
            output_df.to_excel(output_file, index=False)
            print(f"已生成文件： {output_file}")

        # 清空当前月累计数据，并更新当前月份
        current_month = file_month
        monthly_dataframes = [pd.read_excel(file_path)]

# --------------------------
# 3. 处理最后一个月的数据（如果有剩余）
# --------------------------
if monthly_dataframes:
    df_month = pd.concat(monthly_dataframes, ignore_index=True)
    agg_dict = {
        'wind_speed': 'mean',
        'u_wind_speed': 'mean',
        'v_wind_speed': 'mean',
        'wind_stress': 'mean',
        'u_wind_stress': 'mean',
        'v_wind_stress': 'mean',
        'epv': 'mean'
    }
    grouped = df_month.groupby(['lon', 'lat'], as_index=False).agg(agg_dict)
    output_df = grouped[['lon', 'lat', 'wind_speed', 'u_wind_speed', 'v_wind_speed',
                         'wind_stress', 'u_wind_stress', 'v_wind_stress', 'epv']]
    output_file = os.path.join(output_folder, f'WIND_{current_month}.xlsx')
    output_df.to_excel(output_file, index=False)
    print(f"已生成文件： {output_file}")
