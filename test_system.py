# 测试系统基本功能
from src.detection.face_detector import FaceDetector
from src.detection.pose_estimator import PoseEstimator
import cv2

print("测试系统基本功能...")

# 加载模型
print("加载人脸检测器...")
detector = FaceDetector(model_type="yolov8n-face.pt", device="cuda")
print(f"使用人脸模型: {detector.using_face_model}")

# 加载测试图像
print("加载测试图像...")
cap = cv2.VideoCapture('test1.mp4')
ret, frame = cap.read()
if not ret:
    print("无法读取视频帧")
    exit(1)
print(f"图像形状: {frame.shape}")

# 检测人脸
print("检测人脸...")
faces = detector.detect(frame)
print(f"检测到 {len(faces)} 个人脸")

# 检查关键点
if faces:
    face = faces[0]
    print(f"人脸1 - 边界框: {face.bbox}")
    print(f"人脸1 - 置信度: {face.confidence}")
    print(f"人脸1 - 关键点: {face.landmarks}")
    
    # 测试姿态估计
    if face.landmarks:
        print("测试姿态估计...")
        estimator = PoseEstimator()
        head_pose = estimator.estimate_head_pose(frame, face.landmarks)
        print(f"头部姿态 - yaw: {head_pose.yaw}, pitch: {head_pose.pitch}, roll: {head_pose.roll}, confidence: {head_pose.confidence}")
        
        # 测试视线估计
        gaze = estimator.estimate_gaze_direction(face.landmarks)
        print(f"视线方向 - horizontal: {gaze.horizontal}, vertical: {gaze.vertical}, confidence: {gaze.confidence}")

cap.release()
print("测试完成")
