import pandas
import netCDF4 as ne
import numpy as np
import csv
import glob
import sys
def to_csv(source_file):
    dataset=ne.Dataset(source_file)
print(dataset.variables.keys())
#获取相应数组集合--纬度经度温度深度
lat_set = dataset.variables['lat'][:]
lon_set = dataset.variables['lon'][:]
temp_set=dataset.variables['water_temp'] [:]
dep_set=dataset.variables['depth'][:]
index = [] # 把满足条件的经纬度放入列表index之中
for j in range(len(lat_set)): # j为纬度
    for k in range(len(lon_set)): # k为经度
        if lat_set[j] > 23 and lat_set[j] < 40:
            if lon_set[k] > 118 and lon_set[k] < 131:
                index.append((j, k)) # 插入满足条件的数据
print('输出index列表：')
print(index)
print('-------------------------------------------------------------------')
#文件名不含扩展名
source_file=source_file.split('.')
file_name=source_file[0]
#创建csv目标文件
try:
# 打开目标csv文件
    with open(file_name+'.csv','a',newline='') as targetFile:
# 创建写入流
        writer = csv.writer(targetFile)
# 写入表头
    writer.writerow(('lat', 'lon', 'temperature', 'depth',))
# 写入数据
    for j in range(len(lat_set)): # j为纬度
        for k in range(len(lon_set)): # k为经度
            if lat_set[j] > 23 and lat_set[j] < 40:
                if lon_set[k] > 118 and lon_set[k] < 131:
                    i=0
    writer.writerow((lat_set[j], lon_set[k], temp_set[0][i][j][k], dep_set[i]))
    targetFile.close()#关闭文件
    print('Get'+file_name+'.csv Success!')
except Exception as e:
    print('Error :'+str(e))
if '__name__ ==__main__':
    print("start transfrom!")
to_csv('20150101.nc')
print('Transform successfully')