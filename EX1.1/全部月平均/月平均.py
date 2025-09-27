import os
import pandas as pd

# 输入和输出文件夹路径
input_folder = r"E:\AOcean\a_daima\Predict_BB\predict_all\fanyan\M0\01"
output_file = r"E:\AOcean\a_daima\Predict_BB\predict_all\fanyan\M0\DOHBB_01.xlsx"

# 存储所有数据
all_data = []

# 遍历文件夹中的所有 Excel 文件
for file_name in os.listdir(input_folder):
    file_path = os.path.join(input_folder, file_name)

    # 判断是否为 Excel 文件
    if file_name.endswith(('.xls', '.xlsx')):
        # 读取 Excel 文件
        df = pd.read_excel(file_path)

        # 检查是否包含 'lon', 'lat', 'doh' 列
        if 'lon' not in df.columns or 'lat' not in df.columns or 'DOH' not in df.columns:
            print(f"文件 {file_name} 缺少必要列，跳过...")
            continue

        # 只保留相关列
        df = df[['lon', 'lat', 'DOH']]
        all_data.append(df)
        print(f"已读取文件 {file_name}")
    else:
        print(f"跳过不支持的文件格式：{file_name}")

# 合并所有数据
if all_data:
    combined_data = pd.concat(all_data, ignore_index=True)

    # 按 lon 和 lat 分组，计算平均值和计数
    grouped = combined_data.groupby(['lon', 'lat']).agg(
        avg_doh=('DOH', 'mean'),
        count_doh=('DOH', 'count')
    ).reset_index()

    # 只保留计数为 12 的数据
    filtered = grouped[grouped['count_doh'] == 12]

    # 保存结果到新的 Excel 文件
    filtered.to_excel(output_file, index=False)
    print(f"所有数据已处理完成，并保存到 {output_file}")
else:
    print("没有找到有效的 Excel 文件！")