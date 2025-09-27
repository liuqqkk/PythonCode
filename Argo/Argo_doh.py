import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

# 读取CSV文件
filepath = 'F:/AAAocean/a_daima/data_California/5904021_doh.csv'  # 根据实际路径调整
data = pd.read_csv(filepath)

# 打印列名以检查是否有拼写错误
print(data.columns)

# 提取列数据
lon = data['LONGITUDE (degree_east)']
lat = data['LATITUDE (degree_north)']
doh = data['DOX2_ADJUSTED (micromole/kg)']
dep = data['PRES (decibar)']
time_str = data['DATE (YYYY-MM-DDTHH:MI:SSZ)']

# 转换时间字符串为datetime对象
parsed_time = pd.to_datetime(time_str, format='%Y-%m-%dT%H:%M:%SZ')

# 添加解析后的时间列到DataFrame中
data['parsed_time'] = parsed_time

# 保留唯一时间点的记录
unique_times = data['parsed_time'].unique()

results = []

for unique_time in unique_times:
    subset = data[data['parsed_time'] == unique_time]
    subset = subset.dropna(subset=['PRES_QC', 'DOX2_ADJUSTED_QC'])

    if not subset.empty:
        doh1 = subset['DOX2_ADJUSTED (micromole/kg)'].values
        dep1 = subset['PRES (decibar)'].values

        # 保证溶解氧和深度值唯一，使用第一个出现的值
        _, unique_idx = np.unique(doh1, return_index=True)
        doh1 = doh1[unique_idx]
        dep1 = dep1[unique_idx]

        # 找到溶解氧值为63时对应的最小深度
        target_oxygen = 63
        depths = []
        for k in range(len(doh1) - 1):
            if (doh1[k] >= target_oxygen and doh1[k + 1] <= target_oxygen) or (doh1[k] <= target_oxygen and doh1[k + 1] >= target_oxygen):
                interpolator = interp1d(doh1[k:k+2], dep1[k:k+2], kind='linear')
                depths.append(interpolator(target_oxygen))

        if depths:
            min_depth = min(depths)
            results.append({
                'time_str': unique_time.strftime('%Y%m%d'),
                'DOH63_dep': min_depth,
                'doh': target_oxygen
            })

# 创建结果DataFrame
results_df = pd.DataFrame(results)

# 保存结果到Excel文件
output_filepath = 'F:/AAAocean/a_daima/data_California/DOH_5904021.xlsx'  # 更改文件名以确保没有冲突
results_df.to_excel(output_filepath, index=False)

print('Excel表格已保存。')
