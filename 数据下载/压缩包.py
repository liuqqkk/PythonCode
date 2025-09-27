import os
import shutil
import bz2
"""
def extract_all_bz2_archives(source_folder, destination_folder):
    # 遍历源文件夹中的所有文件
    for root, dirs, files in os.walk(source_folder):
        for file in files:
            # 检查文件是否是bz2压缩包
            if file.endswith('.bz2'):
                archive_path = os.path.join(root, file)
                # 对.bz2文件进行解压缩
                with bz2.open(archive_path, 'rb') as source, open(archive_path[:-4], 'wb') as destination:
                    shutil.copyfileobj(source, destination)
                # 删除原始的.bz2文件
                os.remove(archive_path)

# 调用函数并指定源文件夹和目标文件夹路径
source_folder = 'F:/Wind2013-2017/daily/2011'
destination_folder = 'F:/Wind2013-2017/daily/1'
extract_all_bz2_archives(source_folder, destination_folder)"""
def move_nc_files(source_folder, destination_folder):
    for root, dirs, files in os.walk(source_folder):
        for file in files:
            if file.endswith('.nc'):
                # 构建完整的文件路径
                file_path = os.path.join(root, file)
                # 构建目的地路径
                destination_path = os.path.join(destination_folder, file)
                # 移动文件
                shutil.move(file_path, destination_path)

# 调用函数并指定源文件夹和目标文件夹路径
source_folder = r'F:\Data\Wind2013-2017\daily\05'
destination_folder = r'F:\Data\Wind2013-2017\daily'
move_nc_files(source_folder, destination_folder)

