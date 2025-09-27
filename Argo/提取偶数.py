import pandas as pd

# 读取 Excel 文件
file_path = r'E:\Data\ARGO\BB\ARGO_BB_特别3.xlsx'
data = pd.read_excel(file_path)

# 获取偶数行 (索引从0开始，所以+1后是偶数的为奇数索引)
even_rows = data.iloc[1::2].reset_index(drop=True)

# 获取剩余的奇数行
odd_rows = data.iloc[0::2].reset_index(drop=True)

# 将偶数行追加到奇数行的后面
result = pd.concat([odd_rows, even_rows], ignore_index=True)

# 保存结果到新文件
result.to_excel(r'E:\Data\ARGO\BB\ARGO_BB_3.xlsx', index=False)