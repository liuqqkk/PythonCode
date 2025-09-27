import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

# Example 1 - ENSO+ and ENSO-
enso_df = pd.read_excel('nino34.xlsx', header=0)
enso_year = enso_df.iloc[:, 0].values
enso = enso_df.iloc[:, 1:].values.flatten()

# --- ENSO+ ---
tf = (enso >= 0.5).astype(float)  # 改为float
labels = np.unique(tf[~np.isnan(tf)])  # 筛掉NaN再看剩余标签
event_collect = []

for label in labels:
    # label 要么是 0.0，要么是 1.0
    if label == 1.0:
        count = np.sum(tf == label)
        # 如果事件长度 < 5，就把它剔除
        if count < 5:
            tf[tf == label] = np.nan  # 设置为NaN
        else:
            event_collect.append([label, count])

# --- ENSO- ---
tf_l = (enso <= -0.5).astype(float)  # 改为float
labels_l = np.unique(tf_l[~np.isnan(tf_l)])
event_collect_l = []

for label in labels_l:
    if label == 1.0:
        count = np.sum(tf_l == label)
        if count < 5:
            tf_l[tf_l == label] = np.nan
        else:
            event_collect_l.append([label, count])

# 时间序列
dates = []
for year in enso_year:
    # 每个 year 对应12个月，每个月会flatten到 enso 里，这里要和您数据结构对应
    # 如果跟MATLAB完全一致，还需检查如何对应 monthly 的数据
    # 这里仅示例按月构造（可根据实际数据改写）
    for month in range(1, 13):
        # 保证不会越界
        if len(dates) < len(enso):
            dates.append(datetime.datetime(year, month, 15))
dates = np.array(dates)

# 绘图
plt.figure(figsize=(10, 6))
plt.plot(dates, enso, linewidth=1, color='k', label='ONI')

# 填充 ENSO+ 区域
mask_enso_pos = ~np.isnan(tf)  # True/False
plt.fill_between(dates[mask_enso_pos], enso[mask_enso_pos], 0, color='red', alpha=0.5, label='ENSO+')

# 填充 ENSO- 区域
mask_enso_neg = ~np.isnan(tf_l)
plt.fill_between(dates[mask_enso_neg], enso[mask_enso_neg], 0, color='blue', alpha=0.5, label='ENSO-')

plt.xlim([datetime.datetime(2011, 1, 1), datetime.datetime(2023, 12, 31)])
plt.xlabel('Year', fontsize=12, fontweight='bold')
plt.ylabel('Ocean Niño Index [ONI] (°C)', fontsize=12, fontweight='bold')
plt.legend()
plt.xticks(rotation=45)
plt.show()
