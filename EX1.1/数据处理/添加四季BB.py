import pandas as pd
import os

# 定义季节的判断函数
def determine_season(file_name):
    month = int(file_name[10:12])  # 获取文件名中的月份
    print(f"文件名: {file_name}, 提取的月份: {month}")  # 调试信息
    if month in [3, 4, 5]:
        return [1, 0, 0, 0]  # 春季
    elif month in [6, 7, 8]:
        return [0, 1, 0, 0]  # 夏季
    elif month in [9, 10, 11]:
        return [0, 0, 1, 0]  # 秋季
    else:
        return [0, 0, 0, 1]  # 冬季


# 处理文件夹中的所有Excel文件
folder_path = r'E:\AOcean\a_daima\Predict_BB\predict_all\ALL\150901_151006'  # 替换为你的文件夹路径
for file in os.listdir(folder_path):
    if file.endswith('.xlsx'):
        file_path = os.path.join(folder_path, file)

        # 读取Excel文件
        df = pd.read_excel(file_path)

        # 获取季节数据
        season_data = determine_season(file)

        # 添加四季列
        df[['spring', 'summer', 'autumn', 'winter']] = season_data

        # 保存更新后的文件
        df.to_excel(file_path, index=False)

print("所有文件处理完毕。")
