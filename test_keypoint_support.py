# 详细测试 YOLOv8-Face 模型的关键点支持
from ultralytics import YOLO
import cv2
import numpy as np

print("=== 测试 YOLOv8-Face 关键点支持 ===")

# 加载模型
model = YOLO('yolov8n-face.pt')
print("模型加载成功")

# 检查模型信息
print("\n=== 模型信息 ===")
print(f"模型类型: {type(model)}")
print(f"模型配置: {model.model}")

# 加载测试图像
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
print(f"\n图像形状: {frame.shape}")

# 测试不同推理参数
print("\n=== 测试不同推理参数 ===")

# 测试 1: 默认参数
print("\n测试 1: 默认参数")
try:
    results = model(frame, verbose=False)[0]
    print(f"检测到 {len(results.boxes)} 个人脸")
    print(f"关键点属性存在: {hasattr(results, 'keypoints')}")
    if hasattr(results, 'keypoints'):
        print(f"关键点数据: {results.keypoints}")
        print(f"关键点类型: {type(results.keypoints) if results.keypoints else 'None'}")
except Exception as e:
    print(f"错误: {e}")

# 测试 2: 启用 retina_masks
print("\n测试 2: 启用 retina_masks")
try:
    results = model(frame, retina_masks=True, verbose=False)[0]
    print(f"检测到 {len(results.boxes)} 个人脸")
    print(f"关键点属性存在: {hasattr(results, 'keypoints')}")
    if hasattr(results, 'keypoints'):
        print(f"关键点数据: {results.keypoints}")
except Exception as e:
    print(f"错误: {e}")

# 测试 3: 启用 segments
print("\n测试 3: 启用 segments")
try:
    results = model(frame, segments=True, verbose=False)[0]
    print(f"检测到 {len(results.boxes)} 个人脸")
    print(f"关键点属性存在: {hasattr(results, 'keypoints')}")
    if hasattr(results, 'keypoints'):
        print(f"关键点数据: {results.keypoints}")
except Exception as e:
    print(f"错误: {e}")

# 测试 4: 检查模型配置
print("\n=== 检查模型配置 ===")
try:
    print(f"模型名称: {model.name}")
    print(f"模型任务: {model.task}")
    print(f"模型类别: {model.names}")
except Exception as e:
    print(f"错误: {e}")

# 测试 5: 检查模型输出
print("\n=== 检查模型输出 ===")
try:
    results = model(frame, verbose=False)[0]
    print(f"输出键: {results.__dict__.keys()}")
    if 'keypoints' in results.__dict__:
        print(f"关键点: {results.keypoints}")
    if 'masks' in results.__dict__:
        print(f"掩码: {results.masks}")
    if 'probs' in results.__dict__:
        print(f"概率: {results.probs}")
except Exception as e:
    print(f"错误: {e}")

cap.release()
print("\n=== 测试完成 ===")
