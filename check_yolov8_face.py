# 检查 YOLOv8-Face 模型加载和关键点提取
from ultralytics import YOLO
import cv2
import numpy as np

print("=== 检查 YOLOv8-Face 模型 ===")

# 检查模型文件是否存在
model_path = "yolov8n-face.pt"
import os
if os.path.exists(model_path):
    print(f"✓ 模型文件存在: {model_path}")
else:
    print(f"✗ 模型文件不存在: {model_path}")
    exit(1)

# 加载模型
try:
    model = YOLO(model_path)
    print("✓ 模型加载成功")
    print(f"模型类型: {type(model)}")
except Exception as e:
    print(f"✗ 模型加载失败: {e}")
    exit(1)

# 加载测试图像
print("\n=== 测试图像加载 ===")
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if ret:
    print(f"✓ 图像加载成功，形状: {frame.shape}")
else:
    print("✗ 图像加载失败")
    exit(1)

# 执行检测
print("\n=== 执行检测 ===")
try:
    results = model(frame, verbose=False)[0]
    print(f"✓ 检测完成，找到 {len(results.boxes)} 个人脸")
    
    # 检查关键点
    print("\n=== 检查关键点 ===")
    if hasattr(results, 'keypoints'):
        print(f"✓ 关键点属性存在")
        if results.keypoints is not None:
            print(f"✓ 关键点数据存在")
            print(f"关键点类型: {type(results.keypoints)}")
            
            # 检查关键点的属性
            print("\n=== 关键点属性检查 ===")
            if hasattr(results.keypoints, 'xy'):
                print(f"✓ 有 xy 属性")
                kps_xy = results.keypoints.xy
                print(f"xy 形状: {kps_xy.shape}")
                if kps_xy.shape[0] > 0:
                    print(f"第一个人脸的关键点数量: {kps_xy[0].shape[0]}")
                    print(f"第一个人脸的关键点: {kps_xy[0]}")
            
            if hasattr(results.keypoints, 'data'):
                print(f"✓ 有 data 属性")
                kps_data = results.keypoints.data
                print(f"data 形状: {kps_data.shape}")
        else:
            print("✗ 关键点数据为 None")
    else:
        print("✗ 关键点属性不存在")
        
    # 检查检测结果
    if len(results.boxes) > 0:
        box = results.boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        print(f"\n=== 第一个人脸信息 ===")
        print(f"边界框: ({x1}, {y1}, {x2}, {y2})")
        print(f"置信度: {conf:.2f}")
except Exception as e:
    print(f"✗ 检测失败: {e}")
    import traceback
    traceback.print_exc()

cap.release()
print("\n=== 检查完成 ===")
