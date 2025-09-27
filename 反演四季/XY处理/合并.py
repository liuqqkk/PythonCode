import pandas as pd
import os

# 定义输入、参考和输出文件夹路径
input_folder_col1 = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USXP'  # 包含第一列数据的文件夹
input_folder_col2 = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\USYP'  # 包含第二列数据的文件夹
output_folder = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\US_ALL'  # 存储输出文件的文件夹
reference_file_path = R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演新风速数据\ARGO_US.xlsx'  # 参考文件路径

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 读取参考文件的第二到第六列数据
reference_df = pd.read_excel(reference_file_path, usecols=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# 遍历包含第一列数据的输入文件夹中的所有 Excel 文件
for file_name_col1 in os.listdir(input_folder_col1):
    if file_name_col1.endswith('.xlsx'):
        # 提取第一个文件的前缀（第一个字符到倒数第八个字符）
        prefix = file_name_col1[:-8]  # 截取前缀
        input_path_col1 = os.path.join(input_folder_col1, file_name_col1)

        # 查找对应的第二列数据文件
        matching_file_col2 = None
        for file_name_col2 in os.listdir(input_folder_col2):
            if file_name_col2.startswith(prefix):
                matching_file_col2 = file_name_col2
                break

        if matching_file_col2 is None:
            print(f"未找到对应的第二列文件，跳过文件: {file_name_col1}")
            continue

        # 构造第二列数据文件的路径
        input_path_col2 = os.path.join(input_folder_col2, matching_file_col2)

        # 提取新文件名（第一个字符到倒数第七个字符）
        output_name = file_name_col1[:-7] + 'ALL.xlsx'
        output_path = os.path.join(output_folder, output_name)

        # 读取第一个文件的第二列数据
        df_col1 = pd.read_excel(input_path_col1, usecols=[1])

        # 读取第二个文件的第二列数据
        df_col2 = pd.read_excel(input_path_col2, usecols=[1])

        # 确保两个文件的行数一致
        if len(df_col1) == len(df_col2):
            # 计算和：第一列加上第二列
            df_result = pd.DataFrame()
            df_result['DOH'] = df_col1.iloc[:, 0] + df_col2.iloc[:, 0]
        else:
            print(f"文件 {file_name_col1} 的行数不匹配，跳过该文件。")
            continue

        # 将 `DOH` 列与参考文件的第二到第六列拼接
        combined_df = pd.concat([df_result, reference_df], axis=1)

        # 保存拼接后的结果到新的Excel文件
        combined_df.to_excel(output_path, index=False)

        print(f"已处理文件: {file_name_col1}，结果保存为: {output_path}")

print("批量处理完成！")
