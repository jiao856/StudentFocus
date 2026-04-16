import cv2
import numpy as np
from ultralytics import YOLO

# 加载YOLOv8-Face模型
model = YOLO('yolov8n-face.pt')
print("模型加载成功")

# 加载测试图像
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if not ret:
    print("无法读取视频帧")
    exit(1)

print(f"视频帧形状: {frame.shape}")

# 执行检测
results = model(frame, verbose=False)[0]
print(f"检测到 {len(results.boxes)} 个人脸")

# 检查关键点
if hasattr(results, 'keypoints'):
    print(f"关键点存在: {results.keypoints is not None}")
    if results.keypoints is not None:
        print(f"关键点数据类型: {type(results.keypoints)}")
        print(f"关键点数据: {results.keypoints}")
        
        # 尝试访问数据
        if hasattr(results.keypoints, 'data'):
            print(f"关键点数据形状: {results.keypoints.data.shape}")
            kps_data = results.keypoints.data
            print(f"第一个人脸的关键点: {kps_data[0]}")

# 处理第一个检测结果
if len(results.boxes) > 0:
    box = results.boxes[0]
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    print(f"第一人脸位置: {x1, y1, x2, y2}")
    
    # 提取关键点
    if hasattr(results, 'keypoints') and results.keypoints is not None:
        kps_data = results.keypoints.data
        if len(kps_data) > 0:
            kp = kps_data[0]
            landmarks = []
            for j in range(kp.shape[0]):
                x = float(kp[j, 0])
                y = float(kp[j, 1])
                landmarks.append((x, y))
            print(f"提取的关键点: {landmarks}")
            print(f"关键点数量: {len(landmarks)}")

cap.release()
print("测试完成")
