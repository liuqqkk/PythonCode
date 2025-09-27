import os
import requests


def download_file(link, download_directory):
    try:
        link = link.strip()  # 去除空白符
        if link:
            print(f"开始下载: {link}")
            # 获取文件名
            file_name = os.path.join(download_directory, link.split('/')[-1])

            # 下载文件
            response = requests.get(link)
            with open(file_name, 'wb') as f:
                f.write(response.content)

            print(f"文件 {file_name} 下载成功")
        else:
            print(f"无效的链接: {link}")
    except Exception as e:
        print(f"下载 {link} 时出错: {e}")


def download_links_sequentially(txt_file, download_directory):
    # 如果目录不存在，则创建该目录
    if not os.path.exists(download_directory):
        os.makedirs(download_directory)

    # 读取txt文件中的所有链接
    with open(txt_file, 'r') as file:
        links = file.readlines()

    # 逐个下载文件
    for link in links:
        download_file(link, download_directory)

# 使用示例
txt_file = 'D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/旧daima/提取数据/download_links_2016.txt'  # 指定某个目录下的txt文件路径
download_directory = 'F:/Data/sst'  # 替换为你想保存的目录
download_links_sequentially(txt_file, download_directory)
