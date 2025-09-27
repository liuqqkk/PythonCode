import urllib
import urllib.request
import sys
import bs4
import re
import os

path = []

def extract(url):
    content = urllib.request.urlopen(url).read()
    reg = r'HREF="(.*)">.*'
    url_re = re.compile(reg)
    url_lst = re.findall(url_re, content)

    for lst in url_lst:
        ext = lst.split('.')[-1]

        if ext[-1] == '/':
           newUrl = url + lst
           extract(newUrl)
        else:
            path.append(url + lst)



print("downloading with urllib")
url = 'https://data.remss.com/SST/daily/mw/v05.0/netcdf/2018/'
extract(url)

filePath = 'C:/Users/Administrator/Downloads'
filePath = unicode(filePath, 'utf8')

for p in path:
    fileTitle = p.split('/SST/daily/mw/v05.0/netcdf/2018')[-1]
    file = filePath + fileTitle
    dir = os.path.dirname(file)
    isExists=os.path.exists(dir)

    if isExists == False:
        os.makedirs(dir)
    urllib.urlretrieve(p, file)
