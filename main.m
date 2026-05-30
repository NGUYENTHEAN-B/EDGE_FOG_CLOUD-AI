clc;
clear;
close all;

%% Đến đúng thư mục
cd('C:\Users\tri\Documents\HK1NAM4\DA2\Project');

%% Gọi Python YOLO
json_result = py.yolo_detect.detect('test.jpg');

%% Chuyển Python sang MATLAB string
json_str = char(json_result);

%% Decode JSON
data = jsondecode(json_str);

%% Đọc ảnh
img = imread('test.jpg');

%% Hiển thị ảnh
imshow(img);

hold on;

%% Vẽ từng object
for i = 1:length(data)

    xmin = data(i).xmin;
    ymin = data(i).ymin;
    xmax = data(i).xmax;
    ymax = data(i).ymax;

    width  = xmax - xmin;
    height = ymax - ymin;

    %% Vẽ bounding box
    rectangle( ...
        'Position',[xmin ymin width height], ...
        'EdgeColor','r', ...
        'LineWidth',2);

    %% Hiển thị confidence
    label = sprintf('Conf = %.2f', data(i).conf);

    text( ...
        xmin, ...
        ymin - 10, ...
        label, ...
        'Color','yellow', ...
        'FontSize',12, ...
        'FontWeight','bold');

end

hold off;