import pandas as pd
import os

# 定义源文件夹路径和输出文件夹路径
source_folders = {
    'DOH': r'F:\Data\ARGO\AS\argo_data\DOH1',
    'CHL': r'F:\Data\ARGO\AS\argo_data\CHL',
    'SST': r'F:\Data\ARGO\AS\argo_data\SST_1',
    'SAL': r'F:\Data\ARGO\AS\argo_data\SSS',
    'SLA': r'F:\Data\ARGO\AS\argo_data\SLA',
    'WSP': r'F:\Data\ARGO\AS\argo_data\WIND\WSP',
    'WST': r'F:\Data\ARGO\AS\argo_data\WIND\WST',
}
output_folder = r'F:\Data\ARGO\AS\argo_data\ALL_nowind'

# 定义要读取的列名
columns_to_read = {
    'DOH': ['DOH63_dep', 'time_str'],
    'CHL': ['CHL', 'time_str'],
    'SST': ['SST', 'lon', 'lat', 'Time'],
    'SAL': ['SAL', 'time_str'],
    'SLA': ['time', 'SLA_RS'],
    'WSP': ['time', 'wind_speed'],
    'WST': ['wind_stress']
}

# 获取文件路径并按编号后缀匹配
def get_file_paths_by_suffix(folder):
    files = {}
    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            if filename.endswith('.xlsx'):
                file_suffix = filename.split('_')[1].split('.')[0]  # 提取编号后缀
                files[file_suffix] = os.path.join(root, filename)
    return files

# 读取数据并合并
def merge_data(suffix, files_per_folder):
    dfs = {}
    max_rows = 0

    # 遍历每个文件夹，读取具有相同编号后缀的文件
    for key, files in files_per_folder.items():
        if suffix in files:
            print(f"正在处理文件: {files[suffix]}")
            df = pd.read_excel(files[suffix], usecols=columns_to_read[key])
            dfs[key] = df
            max_rows = max(max_rows, len(df))

    # 对齐所有数据框的行数，使用 reindex 填充较小的DataFrame
    for key in dfs:
        dfs[key] = dfs[key].reindex(range(max_rows))

    # 创建一个合并后的DataFrame
    columns = ['DOH', 'time_str', 'empty1', 'chl', 'time_str_2', 'empty2',
               'sst', 'lon', 'lat', 'time_str_3', 'empty3', 'sss', 'time_str_4', 'empty4',
               'time', 'sla', 'empty5', 'time_2', 'windspeed', 'windstress']
    merged_df = pd.DataFrame(index=range(max_rows), columns=columns)

    # 插入数据
    merged_df.iloc[:, 0:2] = dfs.get('DOH', pd.DataFrame()).values
    merged_df.iloc[:, 3:5] = dfs.get('CHL', pd.DataFrame()).values
    merged_df.iloc[:, 6:10] = dfs.get('SST', pd.DataFrame()).values
    merged_df.iloc[:, 11:13] = dfs.get('SAL', pd.DataFrame()).values
    merged_df.iloc[:, 14:16] = dfs.get('SLA', pd.DataFrame()).values
    merged_df.iloc[:, 17:19] = dfs.get('WSP', pd.DataFrame()).values
    merged_df.iloc[:, 19] = dfs.get('WST', pd.DataFrame()).get('wind_stress', pd.Series())

    return merged_df

# 批量处理每个编号后缀的文件
def batch_process_all_files():
    # 获取每个文件夹中的文件，并按编号后缀匹配
    files_per_folder = {key: get_file_paths_by_suffix(folder) for key, folder in source_folders.items()}

    # 找到所有文件夹中共有的编号后缀
    all_suffixes = set.intersection(*(set(files.keys()) for files in files_per_folder.values()))

    for suffix in all_suffixes:
        print(f"正在处理编号后缀为 {suffix} 的文件...")
        merged_df = merge_data(suffix, files_per_folder)
        output_file = os.path.join(output_folder, f'ALL_{suffix}.xlsx')
        merged_df.to_excel(output_file, index=False, header=True)
        print(f"数据已成功合并到 {output_file}")

batch_process_all_files()
