# 简单测试YOLOv8-Face关键点提取
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO('yolov8n-face.pt')
print('模型加载成功')

# 加载图像
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if not ret:
    print('无法读取视频帧')
    exit(1)

print(f'视频帧形状: {frame.shape}')

# 检测
results = model(frame, verbose=False)[0]
print(f'检测到 {len(results.boxes)} 个人脸')

# 检查关键点
if hasattr(results, 'keypoints'):
    print('关键点存在')
    if results.keypoints is not None:
        print('关键点不为空')
        print(f'关键点类型: {type(results.keypoints)}')
        
        # 尝试访问keypoints的属性
        if hasattr(results.keypoints, 'xy'):
            print('使用xy属性')
            kps = results.keypoints.xy
            print(f'keypoints.xy形状: {kps.shape}')
            if kps.shape[0] > 0:
                print(f'第一个人脸的关键点: {kps[0]}')
        elif hasattr(results.keypoints, 'data'):
            print('使用data属性')
            kps = results.keypoints.data
            print(f'keypoints.data形状: {kps.shape}')
            if kps.shape[0] > 0:
                print(f'第一个人脸的关键点: {kps[0]}')
        else:
            print('无法访问关键点数据')
else:
    print('没有关键点属性')

cap.release()
print('测试完成')
