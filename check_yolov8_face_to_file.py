# 检查 YOLOv8-Face 模型加载和关键点提取，结果保存到文件
from ultralytics import YOLO
import cv2
import numpy as np

# 保存结果到文件
with open('yolov8_face_check.txt', 'w', encoding='utf-8') as f:
    f.write("=== 检查 YOLOv8-Face 模型 ===\n")
    
    # 检查模型文件是否存在
    model_path = "yolov8n-face.pt"
    import os
    if os.path.exists(model_path):
        f.write(f"✓ 模型文件存在: {model_path}\n")
    else:
        f.write(f"✗ 模型文件不存在: {model_path}\n")
        exit(1)
    
    # 加载模型
    try:
        model = YOLO(model_path)
        f.write("✓ 模型加载成功\n")
        f.write(f"模型类型: {type(model)}\n")
    except Exception as e:
        f.write(f"✗ 模型加载失败: {e}\n")
        exit(1)
    
    # 加载测试图像
    f.write("\n=== 测试图像加载 ===\n")
    cap = cv2.VideoCapture('test1.mp4')
    ret, frame = cap.read()
    if ret:
        f.write(f"✓ 图像加载成功，形状: {frame.shape}\n")
    else:
        f.write("✗ 图像加载失败\n")
        exit(1)
    
    # 执行检测
    f.write("\n=== 执行检测 ===\n")
    try:
        results = model(frame, verbose=False)[0]
        f.write(f"✓ 检测完成，找到 {len(results.boxes)} 个人脸\n")
        
        # 检查关键点
        f.write("\n=== 检查关键点 ===\n")
        if hasattr(results, 'keypoints'):
            f.write(f"✓ 关键点属性存在\n")
            if results.keypoints is not None:
                f.write(f"✓ 关键点数据存在\n")
                f.write(f"关键点类型: {type(results.keypoints)}\n")
                
                # 检查关键点的属性
                f.write("\n=== 关键点属性检查 ===\n")
                if hasattr(results.keypoints, 'xy'):
                    f.write(f"✓ 有 xy 属性\n")
                    kps_xy = results.keypoints.xy
                    f.write(f"xy 形状: {kps_xy.shape}\n")
                    if kps_xy.shape[0] > 0:
                        f.write(f"第一个人脸的关键点数量: {kps_xy[0].shape[0]}\n")
                        f.write(f"第一个人脸的关键点: {kps_xy[0]}\n")
                
                if hasattr(results.keypoints, 'data'):
                    f.write(f"✓ 有 data 属性\n")
                    kps_data = results.keypoints.data
                    f.write(f"data 形状: {kps_data.shape}\n")
            else:
                f.write("✗ 关键点数据为 None\n")
        else:
            f.write("✗ 关键点属性不存在\n")
            
        # 检查检测结果
        if len(results.boxes) > 0:
            box = results.boxes[0]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            f.write("\n=== 第一个人脸信息 ===\n")
            f.write(f"边界框: ({x1}, {y1}, {x2}, {y2})\n")
            f.write(f"置信度: {conf:.2f}\n")
    except Exception as e:
        f.write(f"✗ 检测失败: {e}\n")
        import traceback
        f.write(traceback.format_exc())
    
    cap.release()
    f.write("\n=== 检查完成 ===\n")

print("检查完成，结果已保存到 yolov8_face_check.txt")
