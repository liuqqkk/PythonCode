import pandas as pd

# 读取Excel文件
df = pd.read_excel('ARGO_US2_ALL.xlsx')

# 打乱数据
shuffled_df = df.sample(frac=1).reset_index(drop=True)

# 将打乱后的数据保存到新的Excel文件
shuffled_df.to_excel('DATA_US2.xlsx', index=False)
