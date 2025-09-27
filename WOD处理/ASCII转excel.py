#!/usr/bin/env python3
"""
wodASC.f 仿真 Python 脚本（整合所有 cast 数据到单个 Excel 文件）
本脚本用于读取 WOD ASCII 格式的 CTDO 文件，并将每个 cast 的数据提取出来，
输出格式为：CastID、Country、CruiseNo、Year、Month、Day、Latitude、Longitude、
Depth、Temperature、Salinity、Oxygen。
所有 cast 数据整合到一个 Excel 文件中，每行记录包含一个测量点的全部信息。
"""

import pandas as pd


def parse_cast_header(header_line):
    """
    解析 cast 头部（第一行），返回包含 cast 基本信息的字典。

    假定 header_line 为 80 字符定长字符串，字段位置如下：
      - 字符  1         : 固定为 'C'
      - 字符 2-12      : cast 编号
      - 字符 13-14     : 国家代码
      - 字符 15-20     : 航次编号
      - 字符 21-24     : 年份
      - 字符 25-26     : 月份
      - 字符 27-28     : 日
      - 字符 29-36     : 纬度（需除以 1000）
      - 字符 37-45     : 经度（需除以 1000）
      - 字符 46-49     : 深度记录数（nlevels）
      - 字符 50-51     : 变量数量（nvar，CTDO 通常为 3）
    """
    cast_id = header_line[1:12].strip()
    country_code = header_line[12:14].strip()
    cruise_no = header_line[14:20].strip()
    year = header_line[20:24].strip()
    month = header_line[24:26].strip()
    day = header_line[26:28].strip()
    lat_str = header_line[28:36].strip()
    lon_str = header_line[36:45].strip()
    try:
        lat = float(lat_str) / 1000
    except Exception:
        lat = None
    try:
        lon = float(lon_str) / 1000
    except Exception:
        lon = None
    try:
        nlevels = int(header_line[45:49].strip())
    except Exception:
        nlevels = 0
    try:
        nvar = int(header_line[49:51].strip())
    except Exception:
        nvar = 0

    return {
        "cast_id": cast_id,
        "country": country_code,
        "cruise_no": cruise_no,
        "year": year,
        "month": month,
        "day": day,
        "latitude": lat,
        "longitude": lon,
        "nlevels": nlevels,
        "nvar": nvar
    }


def parse_depth_line(line):
    """
    解析单行深度记录（CTDO 文件格式），假定定宽格式：
      - 字符 0:5   : 深度
      - 字符 5:12  : 温度（需要除以 100000）
      - 字符 12:19 : 盐度（需要除以 100000）
      - 字符 19:26 : 溶解氧（需要除以 100000）
    返回 (depth, temperature, salinity, oxygen)
    """
    try:
        depth = float(line[0:5].strip())
    except Exception:
        depth = None
    try:
        temperature = float(line[5:12].strip()) / 100000
    except Exception:
        temperature = None
    try:
        salinity = float(line[12:19].strip()) / 100000
    except Exception:
        salinity = None
    try:
        oxygen = float(line[19:26].strip()) / 100000
    except Exception:
        oxygen = None
    return depth, temperature, salinity, oxygen


def process_wod_file_to_df(input_file):
    """
    读取 WOD ASCII 文件，将所有 cast 的数据提取到一个 DataFrame 中，
    每条记录包含：
       CastID, Country, CruiseNo, Year, Month, Day, Latitude, Longitude,
       Depth, Temperature, Salinity, Oxygen
    """
    records = []
    with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        # 判断是否为 cast 头部（以 'C' 开头）
        if line.startswith("C"):
            header = parse_cast_header(line)
            nlevels = header["nlevels"]
            i += 1
            for j in range(nlevels):
                if i >= len(lines):
                    break
                d_line = lines[i]
                depth, temperature, salinity, oxygen = parse_depth_line(d_line)
                record = {
                    "CastID": header["cast_id"],
                    "Country": header["country"],
                    "CruiseNo": header["cruise_no"],
                    "Year": header["year"],
                    "Month": header["month"],
                    "Day": header["day"],
                    "Latitude": header["latitude"],
                    "Longitude": header["longitude"],
                    "Depth": depth,
                    "Temperature": temperature,
                    "Salinity": salinity,
                    "Oxygen": oxygen
                }
                records.append(record)
                i += 1
        else:
            i += 1
    df = pd.DataFrame(records, columns=["CastID", "Country", "CruiseNo", "Year", "Month", "Day",
                                        "Latitude", "Longitude", "Depth", "Temperature", "Salinity", "Oxygen"])
    return df


def main():
    print("wodASC.f 仿真 Python 脚本（整合所有 cast 到一个 Excel 文件）")
    input_file = input("请输入 WOD ASCII 文件名（例如 CTDO1008）：").strip()
    output_excel = input("请输入输出 Excel 文件名（例如 all_casts.xlsx）：").strip()
    df = process_wod_file_to_df(input_file)
    if df.empty:
        print("没有解析到任何数据。")
    else:
        df.to_excel(output_excel, index=False)
        print(f"Excel 文件已保存为：{output_excel}")


if __name__ == "__main__":
    main()
