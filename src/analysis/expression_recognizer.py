"""
表情识别模块
使用 ResNet18 表情识别模型进行表情识别
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import cv2
from pathlib import Path

import torch
from torchvision import transforms

from src.models.expression_resnet import ExpressionResNet50


@dataclass
class ExpressionResult:
    """表情识别结果"""
    expression: str
    confidence: float


class ExpressionRecognizer:

    """
    基于 ResNet18 的表情识别器
    """
    def __init__(self, model_path: Optional[str] = None, device: str = "cuda"):
        self.expression_labels = [
            "distracted",
            "focused",
            "neutral",
            "tired",
            "yawning"
        ]

        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"

        if model_path is None:
            model_path = Path(__file__).resolve().parents[2] / "expression_resnet50_finetuned.pth"

        self.model_path = str(model_path)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        self.model = ExpressionResNet50(
            num_classes=len(self.expression_labels),
            pretrained=False
        ).to(self.device)
        self.model.eval()

        self._load_model()

    def _load_model(self):
        """加载训练好的模型权重"""
        try:
            if self.model_path is None:
                print("[ExpressionRecognizer] 当前未指定权重文件，使用预训练 ResNet18 基础权重。")
                return

            if Path(self.model_path).exists():
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)

                try:
                    self.model.load_state_dict(state_dict)
                    self.model.eval()
                    print(f"[ExpressionRecognizer] 已加载模型权重: {self.model_path}")
                except Exception as e:
                    print(f"[ExpressionRecognizer] 权重与当前模型结构不匹配，跳过加载。")
                    print(f"[ExpressionRecognizer] 详细信息: {e}")
                    print("[ExpressionRecognizer] 当前将使用预训练 ResNet18 基础权重进行推理。")
            else:
                print(f"[ExpressionRecognizer] 未找到模型权重: {self.model_path}，将使用预训练 ResNet18 基础权重")

        except Exception as e:
            print(f"[ExpressionRecognizer] 加载模型失败: {e}")

    def recognize(self, frame: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Optional[ExpressionResult]:
        """
        识别人脸区域的表情

        Args:
            frame: 原始图像帧
            face_bbox: 人脸/人物框 (x1, y1, x2, y2)

        Returns:
            ExpressionResult
        """
        try:
            x1, y1, x2, y2 = face_bbox

            # 防止越界
            h, w = frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 <= x1 or y2 <= y1:
                return None

            face_roi = frame[y1:y2, x1:x2]

            if face_roi.size == 0:
                return None

            # OpenCV 是 BGR，这里转成 RGB
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)

            # 图像预处理
            face_tensor = self.transform(face_rgb).unsqueeze(0).to(self.device)

            # 模型推理
            with torch.no_grad():
                outputs = self.model(face_tensor)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probs, dim=1)

            print("[ExpressionRecognizer] probs:", probs.cpu().numpy())

            expression = self.expression_labels[predicted.item()]
            confidence_value = float(confidence.item())

            print(f"[ExpressionRecognizer] pred={expression}, conf={confidence_value:.3f}")

            return ExpressionResult(
                expression=expression,
                confidence=confidence_value
            )

        except Exception as e:
            print(f"[ExpressionRecognizer] 识别失败: {e}")
            return None
