import matplotlib.pyplot as plt
import xarray as xr
import netCDF4
import numpy as np
import pathlib as pl

# === 1. 基础路径 ===
root = pl.Path(r"D:\PyCharm 2023.3.4\Code\pythonProject\Code\DMI_ENSO")
txt_path = root / "dmi.txt"       # 请替换为您的 DMI 原始 txt
nc_path  = root / "dmi.nc"
png_path = root / "dmi.png"

# === 2. 读取 txt → 写 NetCDF（一次性缓存，之后可重复读 nc） ===
data_txt = np.loadtxt(txt_path)               # 假设每行: 年份 月1 月2 … 月12

with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as nc:
    nc.createDimension("x", data_txt.shape[1])   # 13 列（年份+12个月）
    nc.createDimension("y", data_txt.shape[0])   # N 行 (年份数)
    var = nc.createVariable("dmi", "f4", ("y", "x"))
    var[:, :] = data_txt

# === 3. 用 xarray 打开 & 整理时间序列 ===
ds   = xr.open_dataset(nc_path)
temp = ds["dmi"]                                # DataArray 维度 (year, 13)

years = temp[:, 0].values                       # 年份列
# 将每年拆成 12 个月的时间点：year + month/12
times = np.repeat(years, 12) + np.tile(np.arange(12) / 12, len(years))
dmi   = temp[:, 1:].values.ravel()              # 连续月序列

# === 4. 强度阈值（可自行调整） ===
# 参照 NOAA/CPC 的 ±0.4 °C 判定 IOD 事件，再按 0.4 °C 递增划分强度
thr   = [0.4, 0.8, 1.2, 1.6]                    # [弱, 中, 强, 极强] 阈值

# === 5. 绘图 ===
plt.figure(figsize=(16, 8), dpi=72)
ax = plt.subplot(111)

# 背景色块：正(红) / 负(蓝) IOD
plt.axhspan(thr[0],  3, facecolor="red",        alpha=0.15)
plt.axhspan(-3, -thr[0], facecolor="royalblue", alpha=0.15)

# DMI 曲线
plt.plot(times, dmi, color="k", lw=1.5)

# 参考线（弱/中/强/极强）
styles = [":", "-.", "--", "-"]
for i, t in enumerate(thr):
    plt.axhline( t, color="red",        linestyle=styles[i], linewidth=1.8)
    plt.axhline(-t, color="royalblue",  linestyle=styles[i], linewidth=1.8)

# 区域填充：正为红，负为蓝
ax.fill_between(times, dmi, 0, where=dmi > 0, color="red",       alpha=0.5)
ax.fill_between(times, dmi, 0, where=dmi < 0, color="royalblue", alpha=0.5)

# 文本标注
ax.text(0.75, 0.68, "Moderate",  color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.75, 0.76, "Strong",    color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.75, 0.84, "Extreme",   color="red",       transform=ax.transAxes, fontsize=15)

ax.text(0.10, 0.30, "Moderate",  color="royalblue", transform=ax.transAxes, fontsize=15)
ax.text(0.10, 0.22, "Strong",    color="royalblue", transform=ax.transAxes, fontsize=15)
ax.text(0.10, 0.14, "Extreme",   color="royalblue", transform=ax.transAxes, fontsize=15)

ax.text(0.02, 0.94,  f"+IOD  (DMI > {thr[0]:.1f} °C)", color="red",       transform=ax.transAxes, fontsize=15)
ax.text(0.76, 0.02,  f"-IOD  (DMI < -{thr[0]:.1f} °C)", color="royalblue", transform=ax.transAxes, fontsize=15)

# 轴标签 / 范围
plt.ylabel("Dipole Mode Index [DMI] (°C)", fontweight="bold", fontsize=22)
plt.xlim(times[0], times[-1])
plt.ylim(-2.5, 2.5)

# —— 新增：每年一个刻度 ——
ax.set_xticks(years)
ax.set_xticklabels([str(int(y)) for y in years], rotation=15, fontsize=22)

# 保存并展示
plt.tight_layout()
plt.savefig(png_path, dpi=1200)
plt.show()
