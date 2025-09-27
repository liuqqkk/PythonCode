import os
import requests
from concurrent.futures import ThreadPoolExecutor

def download_file(link, download_directory):
    try:
        link = link.strip()  # 去除空白符
        if link:
            print(f"开始下载: {link}")
            # 获取文件名
            file_name = os.path.join(download_directory, link.split('/')[-1])

            # 检查文件是否已经存在
            if os.path.exists(file_name):
                print(f"文件 {file_name} 已存在，跳过下载")
                return

            # 下载文件
            response = requests.get(link)
            with open(file_name, 'wb') as f:
                f.write(response.content)

            print(f"文件 {file_name} 下载成功")
        else:
            print(f"无效的链接: {link}")
    except Exception as e:
        print(f"下载 {link} 时出错: {e}")

def download_links_in_parallel(txt_file, download_directory, max_workers=5):
    # 如果目录不存在，则创建该目录
    if not os.path.exists(download_directory):
        os.makedirs(download_directory)

    # 读取txt文件中的所有链接
    with open(txt_file, 'r') as file:
        links = file.readlines()

    # 使用 ThreadPoolExecutor 并行下载
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交下载任务给线程池
        futures = [executor.submit(download_file, link, download_directory) for link in links]

        # 确保所有任务完成
        for future in futures:
            future.result()

# 使用示例
txt_file = r'D:\PyCharm 2023.3.4\Code\pythonProject\Code\旧daima\提取数据\smap.txt'  # 指定某个目录下的txt文件路径
download_directory = r'E:\Data\SSS\SMAP\8day_running1'  # 替换为你想保存的目录
max_workers = 12  # 控制并发下载的线程数
download_links_in_parallel(txt_file, download_directory, max_workers)
