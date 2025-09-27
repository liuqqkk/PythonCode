% 清理环境
clc;
clear;
close all;

% 设置 NetCDF 文件所在的文件夹路径
ncFolderPath = 'E:\Data\SSS\SMAP\8day_running'; % 更新为 SSS 文件所在的路径

% 读取 Excel 文件，提取经度、纬度和日期
excelFilePath = 'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_BB_ALL.xlsx';
dataTable = readtable(excelFilePath);

% 提取经度（第9列）、纬度（第8列）和日期（第14列）
% 假设第14列是数字形式的日期，如 20230926
lon = dataTable{:,9};
lat = dataTable{:,8};
dateData = dataTable{:,14}; % 日期以 YYYYMMDD 数字形式存储

% 将日期转换为 MATLAB datetime 格式
% 先将数字转换为字符串，然后使用 datetime 解析
dateStrings = string(dateData); % 转换为字符串数组
ExcelDateTimes = datetime(dateStrings, 'InputFormat', 'yyyyMMdd');

% 计算对应的年份和 Julian Day
years = year(ExcelDateTimes);
julianDays = day(ExcelDateTimes, 'dayofyear');

% 初始化数组来存储 SSS 值
numDataPoints = length(ExcelDateTimes);
sssValues = nan(numDataPoints,1);

% 初始化进度条（可选）
fprintf('开始提取 SSS 值...\n');
h = waitbar(0, '提取 SSS 值中...');

% 遍历每个数据点，根据日期和经纬度从对应的 .nc 文件中提取 SSS 值
for n = 1:numDataPoints
    dataTime = ExcelDateTimes(n);
    dataLon = lon(n);
    dataLat = lat(n);
    dataYear = years(n);
    dataJulianDay = julianDays(n);
    
    % 将 Julian Day 转换为三位数字符串，前导零
    julianDayStr = sprintf('%03d', dataJulianDay);
    
    % 构建对应的 NetCDF 文件名，格式为 RSS_smap_SSS_L3_8day_running_YYYY_DDD_FNL_v05.3.nc
    ncFileName = sprintf('RSS_smap_SSS_L3_8day_running_%d_%s_FNL_v05.3.nc', dataYear, julianDayStr);
    ncFilePath = fullfile(ncFolderPath, ncFileName);
    
    % 检查文件是否存在
    if ~isfile(ncFilePath)
        warning('文件 %s 不存在，跳过该数据点。', ncFileName);
        continue;
    end
    
    try
        % 获取 NetCDF 文件的信息
        info = ncinfo(ncFilePath);
        varNames = {info.Variables.Name};
        
        % 确认 'sss' 变量存在
        sssVarName = 'sss_smap'; % 修改为实际变量名
        if ismember(sssVarName, varNames)
            sssData = ncread(ncFilePath, sssVarName);
        else
            % 如果 'sss' 变量不存在，列出所有变量名
            disp('NetCDF 文件中的变量:');
            disp(varNames);
            error('变量名 "%s" 未找到，请检查 NetCDF 文件中的实际变量名。', sssVarName);
        end
        
        % 读取经度和纬度变量
        ncLon = ncread(ncFilePath, 'lon'); % 修改为实际变量名
        ncLat = ncread(ncFilePath, 'lat'); % 修改为实际变量名
        
        % 调整经度范围（如果需要）
        if max(ncLon) > 180
            % 如果 NetCDF 文件中的经度范围是 [0, 360]，则将数据点经度转换为 [0, 360]
            if dataLon < 0
                dataLon = dataLon + 360;
            end
        else
            % 如果 NetCDF 文件中的经度范围是 [-180, 180]，则将数据点经度转换为 [-180, 180]
            if dataLon > 180
                dataLon = dataLon - 360;
            end
        end
        
        % 找到最近的经度和纬度索引
        [~, lonIdx] = min(abs(ncLon - dataLon));
        [~, latIdx] = min(abs(ncLat - dataLat));
        
        % 检查 SSS 数据的维度顺序
        sssSize = size(sssData);
        if length(sssSize) ~= 2
            error('SSS 数据的维度不符合预期，预期为 2 维（经度, 纬度），实际为 %d 维。', length(sssSize));
        end
        
        % 提取 SSS 值
        sssValues(n) = sssData(lonIdx, latIdx);
        
    catch ME
        warning('在处理文件 %s 时发生错误: %s', ncFileName, ME.message);
        continue;
    end
    
    % 更新进度条（可选）
    if mod(n, 100) == 0 || n == numDataPoints
        waitbar(n / numDataPoints, h, sprintf('提取 SSS 值中... (%d/%d)', n, numDataPoints));
    end
end

% 关闭进度条（可选）
close(h);
fprintf('SSS 值提取完成。\n');

% 创建一个表格，将时间、经度、纬度和 SSS 值组合在一起
outputTable = table(ExcelDateTimes, lon, lat, sssValues, ...
    'VariableNames', {'Time', 'Longitude', 'Latitude', 'SSS'});

% 定义输出 Excel 文件的路径
outputExcelPath = 'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_BB_ALL_with_SSS.xlsx';

% 将表格写入新的 Excel 文件
try
    writetable(outputTable, outputExcelPath, 'Sheet', 1, 'WriteRowNames', false);
    fprintf('结果已成功保存到 %s\n', outputExcelPath);
catch ME
    warning('无法将结果保存到 Excel 文件: %s', ME.message);
end