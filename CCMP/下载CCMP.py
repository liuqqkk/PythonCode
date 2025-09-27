import os
import pandas as pd
import requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# 1. 读取 Excel 文件，指定 Sheet2
excel_path = r"E:\Data\ARGO\BB\ARGO_BB_ALL.xlsx"  # 修改为你的 Excel 文件路径
sheet_name = "Sheet2"
df = pd.read_excel(excel_path, sheet_name=sheet_name)

# 2. 提取 Excel 表中第 14 列(索引 13)的数据
dates = df.iloc[:, 13]

# 3. 指定下载目录，如果不存在则创建
download_dir = r"E:\Data\WIND\BEFORE"  # 修改为你需要的目标文件夹路径
if not os.path.exists(download_dir):
    os.makedirs(download_dir)

def download_file(date):
    # 将当前行转换为字符串，去除空白
    date_str = str(date).strip()
    # 跳过非纯数字的行（如表头、注释等）
    if not date_str.isdigit():
        print(f"跳过非有效日期行：{date_str}")
        return

    # 使用 "%Y%m%d" 格式解析日期，比如 "20230616" -> 2023-06-16
    try:
        date_obj = datetime.strptime(date_str, "%Y%m%d")
    except ValueError:
        print(f"无法识别的日期格式：{date_str}")
        return

    # 提取年、月、日用于构造 URL
    year = date_obj.strftime("%Y")
    month = date_obj.strftime("%m")
    day = date_obj.strftime("%d")

    # 构造下载链接
    url = f"https://data.remss.com/ccmp/v03.1/Y{year}/M{month}/CCMP_Wind_Analysis_{year}{month}{day}_V03.1_L4.nc"
    print("正在处理：", url)

    # 发起网络请求下载文件
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            # 提取服务器中的原始文件名，保持一致
            file_name = url.split("/")[-1]
            file_path = os.path.join(download_dir, file_name)
            with open(file_path, "wb") as f:
                f.write(response.content)
            print(f"已成功下载文件： {file_path}")
        else:
            print(f"下载失败，状态码：{response.status_code}，URL：{url}")
    except Exception as e:
        print(f"下载 {url} 时发生错误：{e}")

# 使用 ThreadPoolExecutor 实现并行下载，max_workers 可根据需要调整
with ThreadPoolExecutor(max_workers=8) as executor:
    # 为每个日期提交下载任务
    futures = [executor.submit(download_file, d) for d in dates]
    # 等待所有任务完成
    for future in as_completed(futures):
        future.result()  # 如果有异常，会在这里抛出
