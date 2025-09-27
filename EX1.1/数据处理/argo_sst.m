% 清理环境
clc;
clear all;
close all;

% 设置 NetCDF 文件所在的文件夹路径
ncFolderPath = 'E:\Data\sst';

% 读取 Excel 文件，提取经度、纬度和日期
% 使用 readtable 代替 xlsread，推荐在较新的 MATLAB 版本中使用
dataTable = readtable('D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_BB_ALL.xlsx');

% 提取经度（第9列）、纬度（第8列）和日期（第14列）
% 假设第14列是数字形式的日期，如 20230926
lon = dataTable{:,9};
lat = dataTable{:,8};
dateData = dataTable{:,14}; % 日期以 YYYYMMDD 数字形式存储

% 将日期转换为 MATLAB datetime 格式
% 先将数字转换为字符串，然后使用 datetime 解析
dateStrings = string(dateData); % 转换为字符串数组
ExcelDateTimes = datetime(dateStrings, 'InputFormat', 'yyyyMMdd');

% 初始化数组来存储 SST 值
numDataPoints = length(ExcelDateTimes);
sstValues = nan(numDataPoints,1);

% 初始化进度条（可选）
fprintf('开始提取 SST 值...\n');
h = waitbar(0, '提取 SST 值中...');

% 遍历每个数据点，根据日期和经纬度从对应的 .nc 文件中提取 SST 值
for n = 1:numDataPoints
    dataTime = ExcelDateTimes(n);
    dataLon = lon(n);
    dataLat = lat(n);

    % 构建对应的 nc 文件名，格式为 yyyymmdd120000.nc
    dateString = datestr(dataTime, 'yyyymmdd');
    ncFileName = [dateString '120000-REMSS-L4_GHRSST-SSTfnd-MW_IR_OI-GLOB-v02.0-fv05.1.nc'];
    ncFilePath = fullfile(ncFolderPath, ncFileName);

    % 检查文件是否存在
    if ~isfile(ncFilePath)
        warning('文件 %s 不存在，跳过该数据点。', ncFileName);
        continue;
    end

    try
        % 读取经度和纬度变量
        ncLon = ncread(ncFilePath, 'lon'); % 根据实际变量名调整
        ncLat = ncread(ncFilePath, 'lat'); % 根据实际变量名调整

        % 调整经度范围（如果需要）
        if max(ncLon) > 180
            if dataLon < 0
                dataLon = dataLon + 360;
            end
        else
            if dataLon > 180
                dataLon = dataLon - 360;
            end
        end

        % 找到最近的经纬度索引
        [~, lonIdx] = min(abs(ncLon - dataLon));
        [~, latIdx] = min(abs(ncLat - dataLat));

        % 读取 SST 数据
        % 确保 'sst' 是 NetCDF 文件中的正确变量名
        sstVarInfo = ncinfo(ncFilePath, 'analysed_sst');
        dimNames = {sstVarInfo.Dimensions.Name};

        % 确定 SST 变量的维度顺序
        sstStart = ones(1, length(dimNames));
        sstCount = ones(1, length(dimNames));

        for k = 1:length(dimNames)
            switch lower(dimNames{k}) % 转为小写以避免大小写问题
                case {'lon', 'longitude'}
                    sstStart(k) = lonIdx;
                case {'lat', 'latitude'}
                    sstStart(k) = latIdx;
                case 'time'
                    sstStart(k) = 1; % 只有一个时间点
                otherwise
                    % 如果有其他维度，例如 'depth'，需要处理
                    sstStart(k) = 1;
            end
        end

        % 读取 SST 值
        sst = ncread(ncFilePath, 'analysed_sst', sstStart, sstCount);
        sstValues(n) = sst;

    catch ME
        warning('在处理文件 %s 时发生错误: %s', ncFileName, ME.message);
        continue;
    end

    % 更新进度条（可选）
    if mod(n, 100) == 0 || n == numDataPoints
        waitbar(n / numDataPoints, h, sprintf('提取 SST 值中... (%d/%d)', n, numDataPoints));
    end
end

% 关闭进度条（可选）
close(h);
fprintf('SST 值提取完成。\n');

% 创建一个表格，将时间、经度、纬度和 SST 值组合在一起
outputTable = table(ExcelDateTimes, lon, lat, sstValues, ...
    'VariableNames', {'Time', 'Longitude', 'Latitude', 'SST'});

% 定义输出 Excel 文件的路径
outputExcelPath = 'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_BB_ALL_with_SST.xlsx';

% 将表格写入新的 Excel 文件
try
    writetable(outputTable, outputExcelPath, 'Sheet', 1, 'WriteRowNames', false);
    fprintf('结果已成功保存到 %s\n', outputExcelPath);
catch ME
    warning('无法将结果保存到 Excel 文件: %s', ME.message);
end