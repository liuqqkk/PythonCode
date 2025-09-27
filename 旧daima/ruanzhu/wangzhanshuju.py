path_r = r"C:\Users\Administrator\PycharmProjects\pythonProject\SST2004.txt"
with open(path_r,"r") as f:
    data = f.read()
path_w = r"C:\Users\Administrator\PycharmProjects\pythonProject\SST2004chuli.txt"
with open(path_w,"w") as f:
    i = -1
    j = data.rfind('https')
    while i < j:
        start = i+1
        i = data.index('https',start)
        result = data[i:i+14]
        f.write(result)
        f.wirte('\n')
