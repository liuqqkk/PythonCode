# -*- coding: utf-8 -*-

import netCDF4 as nc
import pandas as pd
import numpy as np

file = r'C:\Users\laidefa\Documents\WeChat Files\wxid_sw830nx7s59721\FileStorage\File\2022-01\GPM20180831.nc4'
dataset =nc.Dataset(file)
all_vars=dataset.variables.keys()
# print(len(all_vars))
#获取所有变量信息
all_vars_info = dataset.variables.items()
all_vars_info = list(all_vars_info)
# print(all_vars_info)
precipitationCal=dataset.variables['precipitationCal'][:]
print(precipitationCal.shape)
q,w,k=precipitationCal.shape
var_data = np.array(precipitationCal)

res=[]
for i in range(0,w):
    for j in range(0,k):
        print(var_data[0][i][j])
        res.append(var_data[0][i][j])

print(len(res))


