import os
import shutil

# 定义输入和输出文件夹路径
input_folder = r"E:\AOcean\a_daima\Predict_BB\predict_all\fanyan\ALL_M"
output_folder = r"E:\AOcean\a_daima\Predict_BB\predict_all\fanyan\M0"

# 确保输出文件夹存在
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历文件夹中的文件
for file in os.listdir(input_folder):
    # 检查是否是Excel文件
    if file.endswith(".xlsx") or file.endswith(".xls"):
        print(f"正在处理文件: {file}")
        # 提取文件名中的月份信息
        filename = os.path.splitext(file)[0]
        if len(filename) >= 10 and filename.startswith("DOHBB"):
            year_month = filename[-6:]  # 提取yyyymm
            month = year_month[4:6]  # 提取月份部分

            # 创建目标月份文件夹路径
            month_folder = os.path.join(output_folder, month)

            # 如果目标文件夹不存在，则创建
            if not os.path.exists(month_folder):
                os.makedirs(month_folder)
                print(f"创建文件夹: {month_folder}")

            # 移动文件到目标文件夹
            source_file = os.path.join(input_folder, file)
            target_file = os.path.join(month_folder, file)
            print(f"移动文件 {source_file} 到 {target_file}")
            shutil.move(source_file, target_file)

print("文件移动完成！")