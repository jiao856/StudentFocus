import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# 加载YOLOv8-Face模型
model_path = "yolov8n-face.pt"
if not Path(model_path).exists():
    print(f"模型文件不存在: {model_path}")
    exit(1)

model = YOLO(model_path)
print(f"成功加载模型: {model_path}")

# 加载测试图像
image_path = "test1.mp4"
cap = cv2.VideoCapture(image_path)

if not cap.isOpened():
    print(f"无法打开视频: {image_path}")
    exit(1)

# 读取第一帧
ret, frame = cap.read()
if not ret:
    print("无法读取视频帧")
    exit(1)

print(f"视频帧形状: {frame.shape}")

# 执行检测
results = model(frame, verbose=False)[0]

print(f"检测到的目标数量: {len(results.boxes)}")

# 检查关键点
if hasattr(results, 'keypoints'):
    print(f"关键点存在: {results.keypoints}")
    if results.keypoints is not None:
        print(f"关键点类型: {type(results.keypoints)}")
        print(f"关键点数据: {results.keypoints.data}")
        print(f"关键点形状: {results.keypoints.data.shape}")

# 处理每个检测结果
for i, box in enumerate(results.boxes):
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    conf = float(box.conf[0])
    print(f"人脸 {i+1}: 位置={x1,y1,x2,y2}, 置信度={conf:.2f}")
    
    # 尝试提取关键点
    if hasattr(results, 'keypoints') and results.keypoints is not None:
        kps_data = results.keypoints.data
        if len(kps_data) > i:
            kp = kps_data[i]
            print(f"  关键点: {kp}")
            if kp.shape[0] > 0:
                landmarks = []
                for j in range(kp.shape[0]):
                    x = float(kp[j, 0])
                    y = float(kp[j, 1])
                    landmarks.append((x, y))
                print(f"  提取的关键点: {landmarks}")

cap.release()
print("测试完成")
