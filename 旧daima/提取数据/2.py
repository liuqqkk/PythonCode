import requests
from bs4 import BeautifulSoup
import re
import urllib3
import os

# 忽略未验证HTTPS请求的警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 目标网址
base_url = 'https://data.remss.com'
# 设定年份和月份的范围
start_year = 2003
end_year = 2024
months = [f'M{str(month).zfill(2)}' for month in range(1, 13)]  # M01, M02, ..., M12

# 创建一个存储下载链接的目录
os.makedirs('D:/PyCharm 2023.3.4/代码/pythonProject/.venv/代码/旧daima/提取数据', exist_ok=True)

# 设置请求会话
session = requests.Session()

# 遍历每个年份和月份
for year in range(start_year, end_year + 1):
    download_links = []
    for month in months:
        year_url = f'{base_url}/ccmp/v03.1/Y{year}/{month}/'

        try:
            response = session.get(year_url, verify=False)

            # 如果请求成功
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')

                # 查找所有的<a>标签，并获取其中的href属性
                links = soup.find_all('a', href=True)

                # 过滤出符合文件格式的下载链接（例如.nc文件）
                for link in links:
                    href = link['href']
                    # 只匹配.nc文件并处理相对路径
                    if re.search(r'\.nc$', href):
                        # 如果链接是相对路径，则拼接基础URL
                        if href.startswith('/'):
                            full_link = base_url + href
                        else:
                            full_link = year_url + href
                        download_links.append(full_link)
            else:
                print(f"无法访问 {year_url}，状态码: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"请求 {year_url} 时出错: {e}")

    # 将每年和每月的下载链接保存到一个单独的文件中
    with open(f'D:/PyCharm 2023.3.4/Code/pythonProject/Code/旧daima/提取数据/links_{year}.txt', 'a') as file:
        for link in download_links:
            file.write(link + '\n')

    print(f'{year} 年共找到 {len(download_links)} 个下载链接。')

print("所有年份的下载链接提取完成。")
