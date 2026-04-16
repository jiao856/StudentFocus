# 简单测试YOLOv8-Face
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO('yolov8n-face.pt')
print('模型加载成功')

# 加载视频
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if not ret:
    print('无法读取视频帧')
    exit(1)

# 检测
results = model(frame, verbose=False)[0]
print(f'检测到 {len(results.boxes)} 个人脸')

# 检查关键点
if hasattr(results, 'keypoints'):
    print('关键点存在')
    keypoints = results.keypoints
    print(f'关键点类型: {type(keypoints)}')
    
    # 尝试访问xy属性
    if hasattr(keypoints, 'xy'):
        print('使用xy属性')
        kps = keypoints.xy
        print(f'keypoints.xy: {kps}')
        print(f'keypoints.xy形状: {kps.shape}')
else:
    print('没有关键点属性')

cap.release()
print('测试完成')
