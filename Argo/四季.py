import pandas as pd

# 加载上传的Excel文件
file_path = r'F:\Data\ARGO\US2\ARGO_US2_ALL.xlsx'
data = pd.read_excel(file_path)

# 定义函数用于分配季节
def assign_season(row):
    month = int(str(row['time'])[4:6])  # 从'time'列（YYYYMMDD格式）提取月份
    if 3 <= month <= 5:
        return [1, 0, 0, 0]  # 春季
    elif 6 <= month <= 8:
        return [0, 1, 0, 0]  # 夏季
    elif 9 <= month <= 11:
        return [0, 0, 1, 0]  # 秋季
    else:
        return [0, 0, 0, 1]  # 冬季

# 应用函数来为数据分配季节
season_columns = data.apply(assign_season, axis=1, result_type="expand")
season_columns.columns = ["spring", "summer", "autumn", "winter"]

# 将季节列合并到原始数据中
data_with_seasons = pd.concat([data, season_columns], axis=1)

# 将更新后的数据覆盖保存到源文件
data_with_seasons.to_excel(file_path, index=False)
