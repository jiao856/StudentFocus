# 测试系统基本功能，结果保存到文件
import cv2
import numpy as np
import time
import json
from datetime import datetime
from pathlib import Path

# 确保结果目录存在
results_dir = Path('results')
results_dir.mkdir(exist_ok=True)

# 导入系统模块
try:
    from src.detection.face_detector import FaceDetector
    from src.detection.pose_estimator import PoseEstimator
    from src.analysis.focus_analyzer import FocusAnalyzer
    print("✓ 成功导入系统模块")
except Exception as e:
    print(f"✗ 导入模块失败: {e}")
    exit(1)

# 初始化系统组件
try:
    face_detector = FaceDetector(model_type='yolov8n-face.pt')
    pose_estimator = PoseEstimator()
    focus_analyzer = FocusAnalyzer()
    print("✓ 成功初始化系统组件")
except Exception as e:
    print(f"✗ 初始化组件失败: {e}")
    exit(1)

# 加载测试视频
try:
    cap = cv2.VideoCapture('test1.mp4')
    if not cap.isOpened():
        print("✗ 无法打开测试视频")
        exit(1)
    print("✓ 成功加载测试视频")
except Exception as e:
    print(f"✗ 加载视频失败: {e}")
    exit(1)

# 测试配置
frame_count = 0
max_frames = 100  # 测试100帧
test_results = []
start_time = time.time()

print("\n=== 开始测试 ===")

while cap.isOpened() and frame_count < max_frames:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 检测人脸
    detections = face_detector.detect(frame)
    
    # 分析每个人脸
    for i, detection in enumerate(detections):
        # 估计姿态
        head_pose = pose_estimator.estimate_head_pose(frame, detection.landmarks)
        gaze = pose_estimator.estimate_gaze_direction(detection.landmarks)
        
        # 计算专注度
        student_id = f"student_{i}"
        focus_score = focus_analyzer.analyze(
            student_id=student_id,
            head_pose=head_pose,
            gaze_direction=gaze,
            landmarks=detection.landmarks
        )
        
        # 保存结果
        test_results.append({
            'frame': frame_count,
            'student_id': student_id,
            'focus_score': focus_score.total,
            'posture_score': focus_score.posture,
            'gaze_score': focus_score.gaze,
            'expression_score': focus_score.expression,
            'temporal_score': focus_score.temporal,
            'head_pose': {
                'yaw': head_pose.yaw,
                'pitch': head_pose.pitch,
                'roll': head_pose.roll,
                'confidence': head_pose.confidence
            },
            'gaze': {
                'horizontal': gaze.horizontal,
                'vertical': gaze.vertical,
                'confidence': gaze.confidence
            },
            'landmarks_count': len(detection.landmarks) if detection.landmarks else 0
        })
    
    frame_count += 1
    if frame_count % 10 == 0:
        print(f"处理帧: {frame_count}/{max_frames}")

# 结束测试
cap.release()
end_time = time.time()
duration = end_time - start_time

# 计算统计信息
if test_results:
    focus_scores = [r['focus_score'] for r in test_results]
    avg_focus = np.mean(focus_scores)
    max_focus = np.max(focus_scores)
    min_focus = np.min(focus_scores)
    
    # 保存结果
    timestamp = int(time.time())
    log_file = results_dir / f"test_log_{timestamp}.json"
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)
    
    # 保存统计信息
    stats_file = results_dir / f"test_stats_{timestamp}.json"
    stats = {
        'total_frames': frame_count,
        'total_detections': len(test_results),
        'duration': duration,
        'average_focus': avg_focus,
        'max_focus': max_focus,
        'min_focus': min_focus,
        'timestamp': datetime.now().isoformat()
    }
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # 输出结果
    print("\n=== 测试结果 ===")
    print(f"总帧数: {frame_count}")
    print(f"总检测数: {len(test_results)}")
    print(f"测试时长: {duration:.2f} 秒")
    print(f"平均专注度: {avg_focus:.2f}")
    print(f"最高专注度: {max_focus:.2f}")
    print(f"最低专注度: {min_focus:.2f}")
    print(f"\n结果已保存到:")
    print(f"- 日志: {log_file}")
    print(f"- 统计: {stats_file}")
else:
    print("\n✗ 未检测到任何人脸")

print("\n=== 测试完成 ===")
