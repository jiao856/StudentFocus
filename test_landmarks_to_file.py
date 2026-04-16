# 测试YOLOv8-Face关键点提取并保存结果到文件
from ultralytics import YOLO
import cv2
import numpy as np

# 加载模型
model = YOLO('yolov8n-face.pt')

# 加载测试图像
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if not ret:
    with open('test_results.txt', 'w') as f:
        f.write('无法读取视频帧\n')
    exit(1)

# 检测
results = model(frame, verbose=False)[0]

# 保存结果到文件
with open('test_results.txt', 'w') as f:
    f.write(f'视频帧形状: {frame.shape}\n')
    f.write(f'检测到 {len(results.boxes)} 个人脸\n')
    
    # 检查关键点
    if hasattr(results, 'keypoints'):
        f.write('关键点存在\n')
        if results.keypoints is not None:
            f.write('关键点不为空\n')
            f.write(f'关键点类型: {type(results.keypoints)}\n')
            
            # 尝试不同的访问方式
            f.write('\n=== 关键点属性 ===\n')
            f.write(f'hasattr(keypoints, "xy"): {hasattr(results.keypoints, "xy")}\n')
            f.write(f'hasattr(keypoints, "data"): {hasattr(results.keypoints, "data")}\n')
            f.write(f'hasattr(keypoints, "cpu"): {hasattr(results.keypoints, "cpu")}\n')
            
            # 尝试xy属性
            if hasattr(results.keypoints, 'xy'):
                f.write('\n=== 使用xy属性 ===\n')
                kps = results.keypoints.xy
                f.write(f'keypoints.xy类型: {type(kps)}\n')
                f.write(f'keypoints.xy形状: {kps.shape}\n')
                if kps.shape[0] > 0:
                    f.write(f'第一个人脸的关键点: {kps[0]}\n')
                    f.write(f'关键点数量: {kps[0].shape[0]}\n')
            
            # 尝试data属性
            if hasattr(results.keypoints, 'data'):
                f.write('\n=== 使用data属性 ===\n')
                kps = results.keypoints.data
                f.write(f'keypoints.data类型: {type(kps)}\n')
                f.write(f'keypoints.data形状: {kps.shape}\n')
                if kps.shape[0] > 0:
                    f.write(f'第一个人脸的关键点: {kps[0]}\n')
                    f.write(f'关键点数量: {kps[0].shape[0]}\n')
        else:
            f.write('关键点为空\n')
    else:
        f.write('没有关键点属性\n')

cap.release()
with open('test_results.txt', 'a') as f:
    f.write('\n测试完成\n')

print('测试完成，结果已保存到 test_results.txt')
