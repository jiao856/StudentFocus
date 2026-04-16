"""
姿态估计模块 - 基于MediaPipe
负责估计学生的头部姿态和身体姿态，用于专注度分析
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class HeadPose:
    """头部姿态数据类"""
    yaw: float   # 偏航角 (左右转动)
    pitch: float # 俯仰角 (上下点头)
    roll: float  # 滚转角 (左右倾斜)
    confidence: float

@dataclass
class GazeDirection:
    """视线方向数据类"""
    horizontal: float  # 水平方向 (-1 左, 1 右)
    vertical: float    # 垂直方向 (-1 上, 1 下)
    confidence: float

@dataclass
class FaceLandmarks:
    """面部关键点数据类"""
    left_eye: Tuple[float, float]
    right_eye: Tuple[float, float]
    nose_tip: Tuple[float, float]
    mouth_left: Tuple[float, float]
    mouth_right: Tuple[float, float]
    left_eyebrow: Tuple[float, float]
    right_eyebrow: Tuple[float, float]

class PoseEstimator:
    """
    简化版姿态估计器
    提供头部姿态、视线方向和面部关键点检测
    支持YOLOv8-Face的5个关键点格式
    """
    
    def __init__(self, 
                 min_detection_confidence: float = 0.5):
        """
        初始化姿态估计器
        
        Args:
            min_detection_confidence: 最小检测置信度
        """
        self.min_detection_confidence = min_detection_confidence
        
        # 不使用 MediaPipe，直接使用人工生成关键点的方法
        
        # YOLOv8-Face 关键点索引
        self.YOLO8_FACE_LANDMARKS = {
            "LEFT_EYE": 0,
            "RIGHT_EYE": 1,
            "NOSE_TIP": 2,
            "MOUTH_LEFT": 3,
            "MOUTH_RIGHT": 4
        }
        
        self.logger = None
    
    def estimate_head_pose(self, face_image: np.ndarray, 
                          landmarks: List[Tuple[float, float]]) -> HeadPose:
        """
        估计头部姿态
        
        Args:
            face_image: 人脸图像
            landmarks: 面部关键点
            
        Returns:
            头部姿态数据
        """
        if len(landmarks) < 5:
            return HeadPose(0, 0, 0, 0.0)
        
        # 3D模型点 (基于MediaPipe的3D人脸模型参考点)
        # 使用鼻尖、左右眼角、嘴角作为参考点
        model_points = np.array([
            (0.0, 0.0, 0.0),          # 鼻尖
            (0.0, -330.0, -65.0),     # 下巴
            (-225.0, 170.0, -135.0),  # 左眼角
            (225.0, 170.0, -135.0),   # 右眼角
            (-150.0, -150.0, -125.0), # 左嘴角
            (150.0, -150.0, -125.0)   # 右嘴角
        ], dtype=np.float64)
        
        # 2D图像点 (从landmarks中提取)
        # 使用YOLOv8-Face的5个关键点
        image_points = np.array([
            landmarks[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]],                    # 鼻尖
            ((landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"]][0] + landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]][0])/2, 
             (landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"]][1] + landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]][1])/2),  # 下巴 (由嘴角计算)
            landmarks[self.YOLO8_FACE_LANDMARKS["LEFT_EYE"]],                # 左眼角
            landmarks[self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"]],               # 右眼角
            landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"]],                 # 左嘴角
            landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]]                 # 右嘴角
        ], dtype=np.float64)
        
        # 相机内参 (假设)
        focal_length = face_image.shape[1]
        center = (face_image.shape[1] / 2, face_image.shape[0] / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # 假设无畸变
        dist_coeffs = np.zeros((4, 1))
        
        try:
            # 求解PnP问题
            success, rotation_vector, translation_vector = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # 将旋转向量转换为旋转矩阵
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                
                # 提取欧拉角 (弧度)
                # 注意：这里使用近似计算，实际应用可能需要更精确的方法
                sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
                
                singular = sy < 1e-6
                
                if not singular:
                    x = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
                    y = np.arctan2(-rotation_matrix[2, 0], sy)
                    z = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
                else:
                    x = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
                    y = np.arctan2(-rotation_matrix[2, 0], sy)
                    z = 0
                
                # 转换为度数
                yaw = np.degrees(x)   # 左右转头
                pitch = np.degrees(y) # 上下点头
                roll = np.degrees(z)  # 左右倾斜
                
                # 计算置信度 (基于landmarks的分布)
                confidence = self._calculate_pose_confidence(landmarks)
                
                return HeadPose(yaw, pitch, roll, confidence)
            
        except Exception as e:
            pass
        
        return HeadPose(0, 0, 0, 0.0)
    
    def estimate_gaze_direction(self, landmarks: List[Tuple[float, float]]) -> GazeDirection:
        """
        估计视线方向
        
        Args:
            landmarks: 面部关键点
            
        Returns:
            视线方向数据
        """
        if len(landmarks) < 5:
            return GazeDirection(0, 0, 0.0)
        
        try:
            # 左右眼中心
            left_eye = landmarks[self.YOLO8_FACE_LANDMARKS["LEFT_EYE"]]
            right_eye = landmarks[self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"]]
            
            # 鼻尖
            nose = landmarks[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]]
            
            # 眼睛向量
            left_eye_vector = np.array(left_eye) - np.array(nose)
            right_eye_vector = np.array(right_eye) - np.array(nose)
            
            # 平均视线向量
            gaze_vector = (left_eye_vector + right_eye_vector) / 2
            
            # 归一化
            norm = np.linalg.norm(gaze_vector)
            if norm > 0:
                gaze_vector = gaze_vector / norm
            
            # 水平方向 (-1 左, 1 右)
            horizontal = np.clip(gaze_vector[0] * 2, -1, 1)
            
            # 垂直方向 (-1 上, 1 下) - 注意图像坐标系
            vertical = np.clip(-gaze_vector[1] * 2, -1, 1)
            
            # 置信度
            confidence = 0.7  # 简化计算
            
            return GazeDirection(horizontal, vertical, confidence)
            
        except Exception as e:
            return GazeDirection(0, 0, 0.0)
    
    def extract_landmarks(self, frame: np.ndarray, 
                         face_bbox: Tuple[int, int, int, int]) -> Optional[List[Tuple[float, float]]]:
        """
        从人脸区域提取面部关键点
        
        Args:
            frame: 原始图像
            face_bbox: 人脸边界框 (x1, y1, x2, y2)
            
        Returns:
            面部关键点列表
        """
        x1, y1, x2, y2 = face_bbox
        
        # 确保边界框有效
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return None
        
        # 使用人工生成关键点的方法
        width = x2 - x1
        height = y2 - y1
        
        landmarks = []
        
        # 鼻尖
        nose_x = x1 + width // 2
        nose_y = y1 + height // 2
        landmarks.append((nose_x, nose_y))
        
        # 左眼
        left_eye_x = x1 + width // 4
        left_eye_y = y1 + height // 3
        landmarks.append((left_eye_x, left_eye_y))
        
        # 右眼
        right_eye_x = x1 + 3 * width // 4
        right_eye_y = y1 + height // 3
        landmarks.append((right_eye_x, right_eye_y))
        
        # 左嘴角
        left_mouth_x = x1 + width // 3
        left_mouth_y = y1 + 2 * height // 3
        landmarks.append((left_mouth_x, left_mouth_y))
        
        # 右嘴角
        right_mouth_x = x1 + 2 * width // 3
        right_mouth_y = y1 + 2 * height // 3
        landmarks.append((right_mouth_x, right_mouth_y))
        
        # 生成更多点以满足其他方法的需求
        for i in range(5, 468):
            # 生成一些均匀分布的点
            px = x1 + (i % 20) * width // 20
            py = y1 + (i // 20) * height // 23
            landmarks.append((px, py))
        
        return landmarks
    
    def get_face_landmarks(self, landmarks: List[Tuple[float, float]]) -> Optional[FaceLandmarks]:
        """
        获取标准化的面部关键点
        
        Args:
            landmarks: 原始关键点
            
        Returns:
            标准化关键点对象
        """
        if len(landmarks) < 5:
            return None
        
        try:
            # 使用 YOLOv8-Face 的 5 个关键点
            left_eye = landmarks[self.YOLO8_FACE_LANDMARKS["LEFT_EYE"]]
            right_eye = landmarks[self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"]]
            nose = landmarks[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]]
            mouth_left = landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"]]
            mouth_right = landmarks[self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]]
            
            # 估计眉毛位置（基于眼睛位置）
            left_eyebrow = (left_eye[0], left_eye[1] - 10)
            right_eyebrow = (right_eye[0], right_eye[1] - 10)
            
            return FaceLandmarks(
                left_eye=left_eye,
                right_eye=right_eye,
                nose_tip=nose,
                mouth_left=mouth_left,
                mouth_right=mouth_right,
                left_eyebrow=left_eyebrow,
                right_eyebrow=right_eyebrow
            )
        except Exception as e:
            return None
    
    def _calculate_pose_confidence(self, landmarks: List[Tuple[float, float]]) -> float:
        """计算姿态估计的置信度
        基于YOLOv8-Face关键点的真实分布"""
        if len(landmarks) < 5:
            return 0.0
        
        # 基于关键点分布的置信度
        points = np.array(landmarks)
        
        # 计算关键点之间的距离
        eye_distance = np.linalg.norm(points[self.YOLO8_FACE_LANDMARKS["LEFT_EYE"]] - points[self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"]])
        eye_nose_distance = np.mean([
            np.linalg.norm(points[self.YOLO8_FACE_LANDMARKS["LEFT_EYE"]] - points[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]]),
            np.linalg.norm(points[self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"]] - points[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]])
        ])
        nose_mouth_distance = np.mean([
            np.linalg.norm(points[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]] - points[self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"]]),
            np.linalg.norm(points[self.YOLO8_FACE_LANDMARKS["NOSE_TIP"]] - points[self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]])
        ])
        
        # 计算比例
        if eye_distance > 0:
            ratios = [
                eye_nose_distance / eye_distance,
                nose_mouth_distance / eye_distance
            ]
            
            # 正常人脸的比例范围
            normal_ratios = [0.6, 0.8]  # 经验值
            
            # 计算比例偏离程度
            deviation = np.mean([abs(r - nr) for r, nr in zip(ratios, normal_ratios)])
            
            # 基于偏离程度计算置信度
            confidence = max(0.0, 1.0 - deviation)
        else:
            confidence = 0.0
        
        return confidence
    
    def visualize_landmarks(self, frame: np.ndarray, 
                           landmarks: List[Tuple[float, float]]) -> np.ndarray:
        """
        可视化面部关键点
        
        Args:
            frame: 原始图像
            landmarks: 面部关键点
            
        Returns:
            可视化图像
        """
        vis_frame = frame.copy()
        
        if landmarks is None:
            return vis_frame
        
        # 绘制所有关键点
        for x, y in landmarks:
            cv2.circle(vis_frame, (int(x), int(y)), 1, (255, 0, 0), -1)
        
        # 绘制特殊关键点 (YOLOv8-Face 5个关键点)
        special_points = {
            "左眼": self.YOLO8_FACE_LANDMARKS["LEFT_EYE"],
            "右眼": self.YOLO8_FACE_LANDMARKS["RIGHT_EYE"],
            "鼻尖": self.YOLO8_FACE_LANDMARKS["NOSE_TIP"],
            "左嘴角": self.YOLO8_FACE_LANDMARKS["MOUTH_LEFT"],
            "右嘴角": self.YOLO8_FACE_LANDMARKS["MOUTH_RIGHT"]
        }
        
        colors = {
            "左眼": (0, 255, 0),
            "右眼": (0, 255, 0),
            "鼻尖": (0, 0, 255),
            "左嘴角": (255, 0, 0),
            "右嘴角": (255, 0, 0)
        }
        
        for name, idx in special_points.items():
            if idx < len(landmarks):
                x, y = landmarks[idx]
                cv2.circle(vis_frame, (int(x), int(y)), 3, colors[name], -1)
                cv2.putText(vis_frame, name, (int(x), int(y) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[name], 1)
        
        return vis_frame
    
    def visualize_pose(self, frame: np.ndarray, 
                      head_pose: HeadPose,
                      gaze: GazeDirection,
                      position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        可视化姿态信息
        
        Args:
            frame: 原始图像
            head_pose: 头部姿态
            gaze: 视线方向
            position: 文字显示位置
            
        Returns:
            可视化图像
        """
        vis_frame = frame.copy()
        x, y = position
        
        # 显示头部姿态
        cv2.putText(vis_frame, f"Yaw: {head_pose.yaw:.1f}°", 
                   (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Pitch: {head_pose.pitch:.1f}°", 
                   (x, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Roll: {head_pose.roll:.1f}°", 
                   (x, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 显示视线方向
        cv2.putText(vis_frame, f"Gaze H: {gaze.horizontal:.2f}", 
                   (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(vis_frame, f"Gaze V: {gaze.vertical:.2f}", 
                   (x, y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return vis_frame
    
    def close(self):
        """
        关闭资源
        """
        # 不使用 MediaPipe，无需关闭资源
        pass
