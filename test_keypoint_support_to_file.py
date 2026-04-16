# 详细测试 YOLOv8-Face 模型的关键点支持，结果保存到文件
from ultralytics import YOLO
import cv2
import numpy as np

with open('keypoint_support_test.txt', 'w', encoding='utf-8') as f:
    f.write("=== 测试 YOLOv8-Face 关键点支持 ===\n")
    
    # 加载模型
    model = YOLO('yolov8n-face.pt')
    f.write("模型加载成功\n")
    
    # 检查模型信息
    f.write("\n=== 模型信息 ===\n")
    f.write(f"模型类型: {type(model)}\n")
    f.write(f"模型配置: {model.model}\n")
    
    # 加载测试图像
    cap = cv2.VideoCapture('test1.mp4')
    ret, frame = cap.read()
    f.write(f"\n图像形状: {frame.shape}\n")
    
    # 测试不同推理参数
    f.write("\n=== 测试不同推理参数 ===\n")
    
    # 测试 1: 默认参数
    f.write("\n测试 1: 默认参数\n")
    try:
        results = model(frame, verbose=False)[0]
        f.write(f"检测到 {len(results.boxes)} 个人脸\n")
        f.write(f"关键点属性存在: {hasattr(results, 'keypoints')}\n")
        if hasattr(results, 'keypoints'):
            f.write(f"关键点数据: {results.keypoints}\n")
            f.write(f"关键点类型: {type(results.keypoints) if results.keypoints else 'None'}\n")
    except Exception as e:
        f.write(f"错误: {e}\n")
    
    # 测试 2: 启用 retina_masks
    f.write("\n测试 2: 启用 retina_masks\n")
    try:
        results = model(frame, retina_masks=True, verbose=False)[0]
        f.write(f"检测到 {len(results.boxes)} 个人脸\n")
        f.write(f"关键点属性存在: {hasattr(results, 'keypoints')}\n")
        if hasattr(results, 'keypoints'):
            f.write(f"关键点数据: {results.keypoints}\n")
    except Exception as e:
        f.write(f"错误: {e}\n")
    
    # 测试 3: 启用 segments
    f.write("\n测试 3: 启用 segments\n")
    try:
        results = model(frame, segments=True, verbose=False)[0]
        f.write(f"检测到 {len(results.boxes)} 个人脸\n")
        f.write(f"关键点属性存在: {hasattr(results, 'keypoints')}\n")
        if hasattr(results, 'keypoints'):
            f.write(f"关键点数据: {results.keypoints}\n")
    except Exception as e:
        f.write(f"错误: {e}\n")
    
    # 测试 4: 检查模型配置
    f.write("\n=== 检查模型配置 ===\n")
    try:
        f.write(f"模型名称: {model.name}\n")
        f.write(f"模型任务: {model.task}\n")
        f.write(f"模型类别: {model.names}\n")
    except Exception as e:
        f.write(f"错误: {e}\n")
    
    # 测试 5: 检查模型输出
    f.write("\n=== 检查模型输出 ===\n")
    try:
        results = model(frame, verbose=False)[0]
        f.write(f"输出键: {results.__dict__.keys()}\n")
        if 'keypoints' in results.__dict__:
            f.write(f"关键点: {results.keypoints}\n")
        if 'masks' in results.__dict__:
            f.write(f"掩码: {results.masks}\n")
        if 'probs' in results.__dict__:
            f.write(f"概率: {results.probs}\n")
    except Exception as e:
        f.write(f"错误: {e}\n")
    
    cap.release()
    f.write("\n=== 测试完成 ===\n")

print("测试完成，结果已保存到 keypoint_support_test.txt")
