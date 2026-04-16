"""
隐私保护模块
实现面部匿名化和数据保护功能
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List

class PrivacyProtector:
    """
    隐私保护工具类
    提供面部匿名化和数据保护功能
    """
    
    def __init__(self, mode: str = "blur", blur_strength: int = 99):
        """
        初始化隐私保护工具
        
        Args:
            mode: 匿名化模式: "blur" (模糊), "pixelate" (像素化), "mask" (掩码)
            blur_strength: 模糊强度，仅用于blur模式
        """
        self.mode = mode
        self.blur_strength = blur_strength
    
    def anonymize_face(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        对面部区域进行匿名化处理
        
        Args:
            image: 原始图像
            face_bbox: 人脸边界框 (x1, y1, x2, y2)
            
        Returns:
            匿名化处理后的图像
        """
        if not face_bbox:
            return image
        
        x1, y1, x2, y2 = face_bbox
        
        # 防止边界框越界
        h, w = image.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return image
        
        # 提取人脸区域
        face_region = image[y1:y2, x1:x2].copy()
        
        # 根据模式进行匿名化处理
        if self.mode == "blur":
            # 高斯模糊
            anonymized_face = cv2.GaussianBlur(face_region, (self.blur_strength, self.blur_strength), 30)
        elif self.mode == "pixelate":
            # 像素化处理
            h_face, w_face = face_region.shape[:2]
            block_size = max(1, min(h_face, w_face) // 10)
            
            # 缩小后放大
            small = cv2.resize(face_region, (w_face // block_size, h_face // block_size), 
                             interpolation=cv2.INTER_LINEAR)
            anonymized_face = cv2.resize(small, (w_face, h_face), interpolation=cv2.INTER_NEAREST)
        elif self.mode == "mask":
            # 纯色掩码
            anonymized_face = np.zeros_like(face_region)
            anonymized_face[:] = (0, 0, 0)  # 黑色掩码
        else:
            # 默认使用模糊
            anonymized_face = cv2.GaussianBlur(face_region, (self.blur_strength, self.blur_strength), 30)
        
        # 将匿名化后的区域放回原图像
        result = image.copy()
        result[y1:y2, x1:x2] = anonymized_face
        
        return result
    
    def anonymize_faces(self, image: np.ndarray, face_bboxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        对多个面部区域进行匿名化处理
        
        Args:
            image: 原始图像
            face_bboxes: 人脸边界框列表
            
        Returns:
            匿名化处理后的图像
        """
        result = image.copy()
        
        for bbox in face_bboxes:
            result = self.anonymize_face(result, bbox)
        
        return result
    
    def anonymize_video_frame(self, frame: np.ndarray, face_bboxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        对视频帧进行面部匿名化处理
        
        Args:
            frame: 视频帧
            face_bboxes: 人脸边界框列表
            
        Returns:
            匿名化处理后的视频帧
        """
        return self.anonymize_faces(frame, face_bboxes)
    
    def encrypt_data(self, data: dict) -> dict:
        """
        对数据进行加密处理
        
        Args:
            data: 原始数据
            
        Returns:
            加密后的数据
        """
        # 这里实现简单的数据加密
        # 实际应用中应该使用更安全的加密方法
        encrypted_data = {}
        
        for key, value in data.items():
            if isinstance(value, str) and len(value) > 0:
                # 简单的字符移位加密
                encrypted_value = ''.join([chr((ord(c) + 1) % 256) for c in value])
                encrypted_data[key] = encrypted_value
            else:
                encrypted_data[key] = value
        
        return encrypted_data
    
    def decrypt_data(self, encrypted_data: dict) -> dict:
        """
        对加密数据进行解密
        
        Args:
            encrypted_data: 加密数据
            
        Returns:
            解密后的数据
        """
        decrypted_data = {}
        
        for key, value in encrypted_data.items():
            if isinstance(value, str) and len(value) > 0:
                # 解密
                decrypted_value = ''.join([chr((ord(c) - 1) % 256) for c in value])
                decrypted_data[key] = decrypted_value
            else:
                decrypted_data[key] = value
        
        return decrypted_data
    
    def mask_personal_info(self, text: str) -> str:
        """
        掩码个人信息
        
        Args:
            text: 包含个人信息的文本
            
        Returns:
            掩码后的文本
        """
        # 简单的掩码处理
        # 实际应用中应该根据具体的个人信息类型进行处理
        if len(text) <= 3:
            return "***"
        elif len(text) <= 6:
            return text[:2] + "***"
        else:
            return text[:3] + "***" + text[-3:]
    
    def check_privacy_compliance(self, data: dict) -> bool:
        """
        检查数据是否符合隐私保护要求
        
        Args:
            data: 要检查的数据
            
        Returns:
            是否符合隐私保护要求
        """
        # 检查是否包含敏感信息
        sensitive_keys = ["name", "id", "phone", "email", "address"]
        
        for key, value in data.items():
            if key.lower() in sensitive_keys:
                if isinstance(value, str) and len(value) > 0:
                    return False
        
        return True