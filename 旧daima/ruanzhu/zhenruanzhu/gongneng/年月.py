from netCDF4 import Dataset
import csv

nc_file = Dataset('D:\PycharmProjects\pythonProject\daima\ruanzhu\zhenruanzhu\gongneng\20210220120000-REMSS-L4_GHRSST-SSTfnd-MW_IR_OI-GLOB-v02.0-fv05.0.nc')
print(nc.variables.keys())

# 获取相应数组集合--纬度经度温度深度
# Dimension
time = nc.variables['time'][:]
lat = nc.variables['lat'][:]
lon = nc.variables['lon'][:]

def getDate(num):
    y = 1901 + num/12
    m = 1 + num % 12
    return "%(year)d-%(month)02d"%{'year':y,'month':m}


for i in range(len(time)):
    outputh=r'pre_data/New_pre' + str(i) + '.csv'
    with open(outputh, 'a', newline='') as fp:
        writer = csv.writer(fp, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        writer.writerow(['time', 'lat', 'lon', 'pre'])
            # 输入经纬度的维数
        for j in range(len(lat)):

            for k in range(len(lon)):
                if str(pre[i][j][k]) not in '--':
                    writer.writerow([getDate(time[i]), lat[j], lon[k], pre[ i, j, k]])
