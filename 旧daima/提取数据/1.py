import requests
from bs4 import BeautifulSoup
import re
import urllib3

# 忽略未验证HTTPS请求的警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 目标网址
base_url = 'https://data.remss.com'
year_url = f'{base_url}/smap/SSS/V05.3/FINAL/L3/8day_running/2021/'

# 存储下载链接的列表
download_links = []

# 设置请求会话
session = requests.Session()

# 获取年份目录的页面内容，并禁用SSL证书验证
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

# 打印所有的下载链接
for download_link in download_links:
    print(download_link)

# 如果需要保存到文件
with open('2021.txt', 'w') as file:
    for link in download_links:
        file.write(link + '\n')

print(f'共找到 {len(download_links)} 个下载链接。')
