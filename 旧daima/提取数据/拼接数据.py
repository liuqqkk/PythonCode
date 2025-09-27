import pandas as pd

# 创建一个新的DataFrame
df_new = pd.DataFrame()

# 第1列：填充为"doh"在第1行，其余填充为0
df_new['doh'] =  [0] * (len(pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\latlon.xlsx').index) )

# 第2列：CHL文件的第3列
df_chl = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\CHL\CHL_201109.xlsx', usecols=[2])
df_new.insert(1, 'chl', df_chl)

# 第3列：SST文件的第3列
df_sst = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\SST\M\SST_201109.xlsx', usecols=[2])
df_new.insert(2, 'sst', df_sst)

# 第4列：SSS文件的第3列
df_sss = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\SSS\NASA\NASA_2011-09.xlsx', usecols=[2])
df_new.insert(3, 'sss', df_sss)

# 第5列：SLA文件的第3列
df_sla = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\SLA\M\SLA_2011_M09.xlsx', usecols=[2])
df_new.insert(4, 'sla', df_sla)

# 第6列：WSP文件的第3列
df_wsp = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\WIND\WSP\M\WSP_201109.xlsx', usecols=[2])
df_new.insert(5, 'windspeed', df_wsp)

# 第7列：WST文件的第3列
df_wst = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\predict_all\WIND\WST\M\WST_201109.xlsx', usecols=[2])
df_new.insert(6, 'windstress', df_wst)

# 第8列：latlon文件的第2列
df_latlon2 = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\latlon.xlsx', usecols=[1])
df_new.insert(7, 'Lat', df_latlon2)

# 第9列：latlon文件的第1列
df_latlon1 = pd.read_excel(r'F:\AAAocean\a_daima\Predict_BB\latlon.xlsx', usecols=[0])
df_new.insert(8, 'Lon', df_latlon1)

# 将结果保存到一个新的Excel文件中
output_path = r'F:\AAAocean\a_daima\Predict_BB\predict_all\ALL\new_data.xlsx'
df_new.to_excel(output_path, index=False)

print(f"数据已成功保存到 {output_path}")
