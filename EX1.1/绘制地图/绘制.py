import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import glob

# 设置文件夹路径和文件列表
folder_path = R'E:\AOcean\a_daima\Predict_US\predict_all\NC\ALL_Y\\'  # 确保路径正确
file_list = sorted(glob.glob(folder_path + "*.nc"))  # 获取所有.nc文件，按名称排序

# 子图参数
ncols = 3  # 每行显示的子图数量
nrows = len(file_list) // ncols + (1 if len(file_list) % ncols != 0 else 0)
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 10), subplot_kw={'projection': ccrs.PlateCarree()})

# 遍历所有文件，逐一绘图
for i, file in enumerate(file_list):
    # 加载数据
    data = xr.open_dataset(file)
    chl = data['DOH']  # 替换为你的目标变量名
    lat = data['lat']
    lon = data['lon']

    # 确定当前子图位置
    ax = axes[i // ncols, i % ncols]

    # 绘制分布图
    chl_plot = ax.pcolormesh(
        lon, lat, chl,
        cmap='jet',  # 颜色方案
        transform=ccrs.PlateCarree(),
        vmin=50, vmax=300  # 修改颜色条范围为 50 到 300
    )
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.set_title(f"Year {2012 + i}", fontsize=10)  # 修改标题字体大小

    # 添加经纬度标签
    if i % ncols == 0:  # 第一列
        ax.set_yticks(lat[::100])  # 调整纬度刻度间隔
        ax.set_yticklabels([f"{y:.1f}°N" for y in lat[::100]], fontsize=7)  # 调整字体大小
    else:
        ax.set_yticks([])

    if i // ncols == nrows - 1:  # 最后一行
        ax.set_xticks(lon[::100])  # 调整经度刻度间隔
        ax.set_xticklabels([f"{x:.1f}°E" for x in lon[::100]], fontsize=7)  # 调整字体大小
    else:
        ax.set_xticks([])

# 移除多余的子图
for j in range(len(file_list), nrows * ncols):
    fig.delaxes(axes.flatten()[j])

# 添加颜色条
cbar = fig.colorbar(
    chl_plot, ax=axes, orientation='vertical', shrink=0.6, pad=0.05,  # `shrink` 控制长度，`pad` 控制位置
    label='dep(m)'  # 修改颜色条标签
)

# 设置颜色条取值范围（颜色条上下限显示清晰）
cbar.set_ticks([50, 100, 150, 200, 250, 300])  # 设置颜色条的刻度范围
cbar.ax.set_yticklabels([f"{t} m" for t in [50, 100, 150, 200, 250, 300]], fontsize=8)  # 设置刻度标签

# 总体布局调整
plt.tight_layout()

# 保存图片到文件
output_path = R'E:\AOcean\a_daima\Predict_US\predict_all\NC\ALL_Y\DOH_distribution_50_300.png'  # 修改为保存路径
plt.savefig(output_path, dpi=300)  # 保存为高分辨率 PNG 文件
plt.show()
