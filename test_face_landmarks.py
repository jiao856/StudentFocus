# 测试YOLOv8-Face关键点提取
import cv2
from ultralytics import YOLO

# 加载模型
model = YOLO('yolov8n-face.pt')
print('模型加载成功')

# 加载测试图像
img = cv2.imread('test1.mp4')
if img is None:
    print('无法读取图像，尝试从视频读取')
    cap = cv2.VideoCapture('test1.mp4')
    ret, img = cap.read()
    if not ret:
        print('无法读取视频帧')
        exit(1)
    cap.release()

print(f'图像形状: {img.shape}')

# 检测
results = model(img, verbose=False)
print(f'检测结果数量: {len(results)}')

# 处理第一个结果
result = results[0]
print(f'检测到 {len(result.boxes)} 个人脸')

# 检查关键点
if hasattr(result, 'keypoints'):
    print('关键点存在')
    keypoints = result.keypoints
    print(f'关键点: {keypoints}')
    
    # 尝试不同的访问方式
    try:
        # 方式1: 使用cpu().data
        if hasattr(keypoints, 'cpu'):
            kps_cpu = keypoints.cpu()
            if hasattr(kps_cpu, 'data'):
                print(f'cpu().data: {kps_cpu.data}')
        
        # 方式2: 使用xy
        if hasattr(keypoints, 'xy'):
            print(f'xy: {keypoints.xy}')
        
        # 方式3: 直接访问
        print(f'直接访问: {keypoints}')
        
    except Exception as e:
        print(f'访问关键点失败: {e}')
else:
    print('没有关键点属性')

print('测试完成')
