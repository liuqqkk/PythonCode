file = open('./xiugai.txt')  # 打开存放链接的TXT文档
num = 0
while 1:
    line = file.readline()  # 逐行读链接
    if not line:
        break
    print("正在下载 第 %d cnf...." % num)
    num += 1
    image_url = line
    ima = image_url.replace('\n', '')  # 去除每行的'\n'，不然会404
    try:
        requests.packages.urllib3.disable_warnings()
        r = requests.get(ima, verify=False)  # 创建响应对象
        path = re.sub("https://data.remss.com/SST/daily/mw/v05.0/netcdf/2018/", "./NCwenjian/", line)
        # 通过re模块的搜索和替换功能，生成下载文档的保存地址
        path = re.sub('\n', '', path + ".cnf.zip")  # 删除path末尾的换行符'\n'
        f = open(path, "wb")
        f.write(r.content)  # 将响应对象的内容写下来
        f.close()
    except Exception as e:
        print('无法下载，%s' % e)
        continue
file.close()
