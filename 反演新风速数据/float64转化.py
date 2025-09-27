import pandas as pd

# 加载数据
data = pd.read_excel('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.xlsx')
#data = pd.read_csv('D:/PyCharm 2023.3.4/代码/pythonProject/代码/反演新风速数据/ARGO_US.csv')
# 将后四列转换为 float64 类型
data[data.columns[-4:]] = data[data.columns[-4:]].astype(float)

# 查看数据类型确认转换成功
print(data.dtypes)

# 将后四列转换回 int64 类型
#[data.columns[-4:]] = data[data.columns[-4:]].astype(int)

# 查看数据类型确认转换成功
#print(data.dtypes)
