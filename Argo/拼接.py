import pandas as pd
import os

# 定义源文件夹路径和输出文件夹路径
source_folders = {
    'DOH': r'F:\Data\ARGO\us2\argo_data\DOH1',
    'CHL': r'F:\Data\ARGO\us2\argo_data\CHL',
    'SST': r'F:\Data\ARGO\us2\argo_data\SST',
    'SSS': r'F:\Data\ARGO\us2\argo_data\SSS',
    'SLA': r'F:\Data\ARGO\us2\argo_data\SLA',
}
output_folder = r'F:\Data\ARGO\us2\argo_data\ALL'

# 定义要读取的列名
columns_to_read = {
    'DOH': ['DOH63_dep', 'lon', 'lat', 'time_str'],
    'CHL': ['CHL', 'lon', 'lat', 'time'],
    'SST': ['SST', 'lon', 'lat', 'Time'],
    'SSS': ['SSS', 'lon', 'lat', 'time'],
    'SLA': ['time', 'lon', 'lat', 'SLA_RS'],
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
    columns = ['doh', 'lon1', 'lat1', 'time_str_1', 'chl', 'lon2', 'lat2', 'time_str_2',
               'sst', 'lon3', 'lat3', 'time_str_3',  'sss', 'lon4', 'lat4', 'time_str_4',
               'time', 'lon5', 'lat5', 'sla']
    merged_df = pd.DataFrame(index=range(max_rows), columns=columns)

    # 插入数据
    merged_df.iloc[:, 0:4] = dfs.get('DOH', pd.DataFrame()).values
    merged_df.iloc[:, 4:8] = dfs.get('CHL', pd.DataFrame()).values
    merged_df.iloc[:, 8:12] = dfs.get('SST', pd.DataFrame()).values
    merged_df.iloc[:, 12:16] = dfs.get('SSS', pd.DataFrame()).values
    merged_df.iloc[:, 16:20] = dfs.get('SLA', pd.DataFrame()).values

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
