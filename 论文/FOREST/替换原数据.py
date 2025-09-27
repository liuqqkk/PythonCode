import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font

# 读取 forest20170101.xlsx 和 ALL20170101.xlsx 文件
forest_df = pd.read_excel('/mnt/data/forest20170101.xlsx')
all_df = pd.read_excel('/mnt/data/ALL20170101.xlsx')

# 函数：创建新的 Excel 文件
def create_new_excel(column_index, filename):
    new_all_df = all_df.copy()
    new_all_df.iloc[:, 0] = forest_df.iloc[:, column_index]
    new_all_df.to_excel(f'/mnt/data/{filename}.xlsx', index=False, header=False)

    # 修改新文件的 A1 单元格内容为 'doh'，字体为宋体11号
    workbook = load_workbook(f'/mnt/data/{filename}.xlsx')
    sheet = workbook.active
    sheet['A1'] = 'doh'
    font = Font(name='宋体', size=11)
    sheet['A1'].font = font
    workbook.save(f'/mnt/data/{filename}.xlsx')

# 生成三个新文件，每个文件分别替换第一列
create_new_excel(0, 'ALL20170101_first')
create_new_excel(1, 'ALL20170101_second')
create_new_excel(2, 'ALL20170101_third')
