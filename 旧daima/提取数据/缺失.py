import os
import pandas as pd
from datetime import datetime

# 文件夹路径
folder_path = r'G:\Data\WIND_NEW\CCMP_WS\D'

# 获取文件夹中现有的所有文件名
existing_files = os.listdir(folder_path)

# 日期范围
start_date = datetime(2003, 1, 1)
end_date = datetime(2024, 8, 31)

# 生成所有日期的文件名列表   RSS_smap_SSS_L3_8day_running_2023_365_FNL_v05.3
date_generated = pd.date_range(start=start_date, end=end_date, freq='D')
expected_files = [f"CCMP_Wind_Analysis_{date.strftime('%Y%m%d')}_V03.1_L4.nc" for date in date_generated]

# 查找缺失的文件
missing_files = [file for file in expected_files if file not in existing_files]

# 输出缺失的文件
print(f"缺失的文件数量: {len(missing_files)}")
if missing_files:
    print("缺失的文件名如下:")
    for file in missing_files:
        print(file)
else:
    print("没有缺失的文件。")
