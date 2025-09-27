% 清理环境
clc;
clear all;
close all;

% 设置 NetCDF 文件所在的文件夹路径
ncFolderPath = 'E:\Data\CHL\M\839700273';

% 读取 Excel 文件，提取经度、纬度和日期
dataTable = readtable('D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_US_ALL_M.xlsx');

% 提取经度（第9列）、纬度（第8列）和日期（第14列）
% 假设第14列是以 yyyymm 格式存储的数字，如 202309
lon = dataTable{:,9};
lat = dataTable{:,8};
dateData = dataTable{:,14}; % 日期以 YYYYMM 数字形式存储

% 将日期转换为 MATLAB datetime 格式
% 先将数字转换为字符串，然后使用 datetime 解析
dateStrings = string(dateData); % 转换为字符串数组
ExcelDateTimes = datetime(dateStrings, 'InputFormat', 'yyyyMM');

% 初始化数组来存储 CHL 值
numDataPoints = length(ExcelDateTimes);
chlValues = nan(numDataPoints,1);

% 初始化进度条（可选）
fprintf('开始提取 CHL 值...\n');
h = waitbar(0, '提取 CHL 值中...');

% 按月对数据点进行分组
months = dateshift(ExcelDateTimes, 'start', 'month');
uniqueMonths = unique(months);
numMonths = length(uniqueMonths);

for m = 1:numMonths
    currentMonth = uniqueMonths(m);
    fprintf('处理月份: %s\n', datestr(currentMonth, 'yyyy-mm'));
    
    % 构建月度 NetCDF 文件名
    % 例如: L3m_20030101-20030131__GLOB_4_GSM-MERMODSWF_CHL1_MO_00.nc
    startDateStr = datestr(currentMonth, 'yyyymmdd');
    endDate = dateshift(currentMonth, 'end', 'month');
    endDateStr = datestr(endDate, 'yyyymmdd');
    ncFileName = sprintf('L3m_%s-%s__GLOB_4_GSM-MERMODVIR_CHL1_MO_00.nc', startDateStr, endDateStr);
    ncFilePath = fullfile(ncFolderPath, ncFileName);
    fprintf('正在处理文件: %s\n', ncFilePath);
    
    % 检查文件是否存在
    if ~isfile(ncFilePath)
        warning('文件 %s 不存在，跳过该月份。', ncFileName);
        continue;
    end
    
    try
        % 读取经度和纬度
        ncLon = ncread(ncFilePath, 'lon'); % 根据实际变量名调整
        ncLat = ncread(ncFilePath, 'lat'); % 根据实际变量名调整
        fprintf('读取经度范围: %.2f - %.2f, 纬度范围: %.2f - %.2f\n', min(ncLon), max(ncLon), min(ncLat), max(ncLat));
        
        % 读取 CHL 数据
        chlVarName = 'CHL1_mean'; % 根据实际变量名调整
        chlData = ncread(ncFilePath, chlVarName);
        
        if isempty(chlData)
            warning('文件 %s 中的 CHL 数据为空。', ncFileName);
            continue;
        end
        
        % 获取 CHL 变量的维度信息以确定维度顺序
        varInfo = ncinfo(ncFilePath, chlVarName);
        dimNames = {varInfo.Dimensions.Name};
        fprintf('CHL 变量维度: %s\n', strjoin(dimNames, ', '));
        
        if length(dimNames) < 2
            error('CHL变量维度不足。');
        end
        
        % 判断 CHL 数据的维度顺序（假设为 [lon, lat] 或 [lat, lon]）
        if strcmpi(dimNames{1}, 'lon') || strcmpi(dimNames{1}, 'longitude')
            isLonFirst = true;
            fprintf('CHL 数据维度顺序: lon, lat\n');
        elseif strcmpi(dimNames{1}, 'lat') || strcmpi(dimNames{1}, 'latitude')
            isLonFirst = false;
            fprintf('CHL 数据维度顺序: lat, lon\n');
        else
            error('无法识别 CHL 变量的维度顺序。');
        end
        
        % 找到当前月份的所有数据点索引
        idxMonth = (months == currentMonth);
        dataIndices = find(idxMonth); % 数据点在 chlValues 中的位置
        dataLons = lon(idxMonth);
        dataLats = lat(idxMonth);
        fprintf('当前月份数据点数: %d\n', length(dataLons));
        
        if isempty(dataLons)
            warning('当前月份 %s 没有对应的数据点。', datestr(currentMonth, 'yyyy-mm'));
            continue;
        end
        
        % 调整经度范围
        if max(ncLon) > 180
            % NetCDF 经度范围是 [0, 360]
            dataLonsAdjusted = dataLons;
            dataLonsAdjusted(dataLons < 0) = dataLons(dataLons < 0) + 360;
            fprintf('经度调整为 [0, 360] 范围。\n');
        else
            % NetCDF 经度范围是 [-180, 180]
            dataLonsAdjusted = dataLons;
            dataLonsAdjusted(dataLons > 180) = dataLons(dataLons > 180) - 360;
            fprintf('经度调整为 [-180, 180] 范围。\n');
        end
        
        % 查找最近的经纬度索引
        % 使用 vectorized approach 以提高效率
        [~, lonIdxs] = min(abs(ncLon - dataLonsAdjusted'), [], 1);
        [~, latIdxs] = min(abs(ncLat - dataLats'), [], 1);
        
        % 显示索引样本以进行调试
        fprintf('经度索引样本: %s\n', mat2str(lonIdxs(1:min(end,5))));
        fprintf('纬度索引样本: %s\n', mat2str(latIdxs(1:min(end,5))));
        
        % 确认索引在有效范围内
        if any(lonIdxs > length(ncLon)) || any(latIdxs > length(ncLat))
            warning('某些索引超出经纬度范围。');
            % 可以选择跳过这些索引或进行其他处理
        end
        
        % 提取 CHL 值并赋值
        for i = 1:length(dataIndices)
            idx = dataIndices(i);
            if isLonFirst
                chlValues(idx) = chlData(lonIdxs(i), latIdxs(i));
            else
                chlValues(idx) = chlData(latIdxs(i), lonIdxs(i));
            end
        end
        
    catch ME
        warning('在处理文件 %s 时发生错误: %s', ncFileName, ME.message);
        continue;
    end
    
    % 更新进度条（可选）
    waitbar(m / numMonths, h, sprintf('提取 CHL 值中... (%d/%d)', m, numMonths));
end

% 关闭进度条（可选）
close(h);
fprintf('CHL 值提取完成。\n');

% 创建一个表格，将时间、经度、纬度和 CHL 值组合在一起
outputTable = table(ExcelDateTimes, lon, lat, chlValues, ...
    'VariableNames', {'Time', 'Longitude', 'Latitude', 'CHL'});

% 定义输出 Excel 文件的路径
outputExcelPath = 'D:\PyCharm 2023.3.4\代码\pythonProject\代码\实验\ARGO_US_ALL_with_CHL1.xlsx';

% 将表格写入新的 Excel 文件
try
    writetable(outputTable, outputExcelPath, 'Sheet', 1, 'WriteRowNames', false);
    fprintf('结果已成功保存到 %s\n', outputExcelPath);
catch ME
    warning('无法将结果保存到 Excel 文件: %s', ME.message);
end