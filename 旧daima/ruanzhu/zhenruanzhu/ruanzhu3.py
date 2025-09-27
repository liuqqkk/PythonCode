# -*- coding: utf-8 -*-
import re
import requests
import pandas
from bs4 import BeautifulSoup
r = requests.get("https://data.remss.com/SST/daily/mw/v05.0/netcdf/2018/")
demo = r.text
soup = BeautifulSoup(demo, "html.parser")
doc = open('../duqu.txt', 'w')
for link in soup.find_all('a'):
    print(link.get('href'), file=doc)
print("Have downloaded")
doc.close()
f = open('../duqu.txt')
lines = f.readlines()
f.close()
for line in lines:
    rs = line.rstrip('\n')
    newname = rs.replace(rs, 'https://data.remss.com' + rs)
    newfile = open('../xiugai.txt', 'a')
    newfile.write(newname + '\n')
    newfile.close()
file = open('../xiugai.txt')
num = 0
while 1:
    line = file.readline()
    if not line:
        break
    print("正在下载 第 %d 行...." % num)
    num += 1
    image_url = line
    ima = image_url.replace('\n', '')
    try:
        requests.packages.urllib3.disable_warnings()
        r = requests.get(ima, verify=False)
        path = re.sub("https://data.remss.com/SST/daily/mw/v05.0/netcdf/2018/", "../NCwenjian/", line)
        path = re.sub('\n', '', path + ".nc")
        f = open(path, "wb")
        f.write(r.content)
        f.close()
    except Exception as e:
        print('无法下载，%s' % e)
        continue
file.close()
