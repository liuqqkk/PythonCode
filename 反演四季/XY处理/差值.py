import pandas as pd
import os

# 定义输入和输出文件夹路径
input_folder = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USXP'  # 替换为包含源文件的文件夹路径
output_folder = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USY'  # 替换为存储输出文件的文件夹路径
reference_file_path = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\标准值Y\ARGO_US_Y.xlsx'  # 替换为要拼接的参考文件路径

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 读取参考文件的第二到第六列数据
reference_df = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6])

# 遍历输入文件夹中的所有 Excel 文件
for file_name in os.listdir(input_folder):
    if file_name.endswith('.xlsx'):
        # 生成文件路径
        input_path = os.path.join(input_folder, file_name)

        # 提取新文件名（第一个字符到倒数第二个字符）
        output_name = file_name[0:-7]
        output_path = os.path.join(output_folder, f'{output_name}Y.xlsx')

        # 读取Excel文件的前两列数据
        df = pd.read_excel(input_path, usecols=[0, 1])

        # 计算差值：第一列减去第二列
        df['DOH'] = df.iloc[:, 0] - df.iloc[:, 1]

        # 提取差值列并重置索引
        difference_df = df[['DOH']].reset_index(drop=True)

        # 将差值列作为第一列，参考文件的第二到第六列作为新文件的第二到第六列
        combined_df = pd.concat([difference_df, reference_df], axis=1)

        # 保存拼接后的结果到新的Excel文件
        combined_df.to_excel(output_path, index=False)

        print(f"已处理文件: {file_name}，结果保存为: {output_path}")

print("批量处理完成！")
