import matplotlib.pyplot as plt
import xarray as xr
import netCDF4
import numpy as np
import pathlib as pl

# === 1. 基础路径 ===
root     = pl.Path(r"D:\PyCharm 2023.3.4\Code\pythonProject\Code\DMI_ENSO")
txt_path = root / "nina34.txt"     # Nino3.4 原始 txt
nc_path  = root / "nino3.4.nc"
png_path = root / "nino3.4.png"

# === 2. 读取 txt → 写 NetCDF（一次性缓存） ===
data_txt = np.loadtxt(txt_path)               # 假设每行: 年份 月1 … 月12

with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as nc:
    nc.createDimension("x", data_txt.shape[1])   # 13 列（年份+12个月）
    nc.createDimension("y", data_txt.shape[0])   # N 行 (年份数)
    var = nc.createVariable("oni", "f4", ("y", "x"))
    var[:, :] = data_txt

# === 3. 用 xarray 打开 & 整理时间序列 ===
ds   = xr.open_dataset(nc_path)
temp = ds["oni"]                                # DataArray 维度 (year, 13)

years = temp[:, 0].values                       # 年份列
# 将每年拆成 12 个月的时间点：year + month/12
times = np.repeat(years, 12) + np.tile(np.arange(12) / 12, len(years))
oni   = temp[:, 1:].values.ravel()              # 连续月序列

# === 4. 强度阈值 ===
# ONI 标准：0.5℃(弱)、1.0℃(中)、1.5℃(强)、2.0℃(极强)
thr = [0.5, 1.0, 1.5, 2.0]

# === 5. 绘图 ===
plt.figure(figsize=(16, 8), dpi=72)
ax = plt.subplot(111)

# 背景色块：El Niño (红) / La Niña (蓝)
plt.axhspan(thr[0],  3, facecolor="red",        alpha=0.15)
plt.axhspan(-3, -thr[0], facecolor="royalblue", alpha=0.15)

# ONI 曲线
plt.plot(times, oni, color="k", lw=1.5)

# 参考线（弱/中/强/极强）
styles = [":", "-.", "--", "-"]
for i, t in enumerate(thr):
    plt.axhline( t, color="red",       linestyle=styles[i], linewidth=1.8)
    plt.axhline(-t, color="royalblue", linestyle=styles[i], linewidth=1.8)

# 区域填充：正为红，负为蓝
ax.fill_between(times, oni, 0, where=oni > 0, color="red",       alpha=0.5)
ax.fill_between(times, oni, 0, where=oni < 0, color="royalblue", alpha=0.5)

# 文本标注
ax.text(0.72, 0.68, "Moderate",  color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.72, 0.76, "Strong",    color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.72, 0.84, "Extreme",   color="red",       transform=ax.transAxes, fontsize=15)

ax.text(0.10, 0.30, "Moderate",  color="royalblue", transform=ax.transAxes, fontsize=15)
ax.text(0.10, 0.22, "Strong",    color="royalblue", transform=ax.transAxes, fontsize=15)
ax.text(0.10, 0.14, "Extreme",   color="royalblue", transform=ax.transAxes, fontsize=15)

ax.text(0.02, 0.94, f"El Niño (ONI > {thr[0]:.1f}°C)", color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.76, 0.02, f"La Niña (ONI < -{thr[0]:.1f}°C)", color="royalblue", transform=ax.transAxes, fontsize=15)

# 轴标签 / 范围
plt.ylabel("Ocean Niño Index (ONI) [°C]", fontweight="bold", fontsize=22)
plt.xlim(times[0], times[-1])
plt.ylim(-3, 3)

# 每年一个刻度
ax.set_xticks(years)
ax.set_xticklabels([str(int(y)) for y in years], rotation=45, fontsize=22)

# 保存并展示
plt.tight_layout()
plt.savefig(png_path, dpi=1200)
plt.show()
