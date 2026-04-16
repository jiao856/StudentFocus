# Student Focus Monitoring System
# Based on YOLO for real-time classroom attention analysis

__version__ = "1.0.0"
__author__ = "StudentFocusYOLO Team"

from .detection.face_detector import FaceDetector
from .detection.pose_estimator import PoseEstimator
from .analysis.focus_analyzer import FocusAnalyzer
from .utils.video_processor import VideoProcessor
from .utils.visualization import Visualizer
from .utils.logger import Logger

__all__ = [
    "FaceDetector",
    "PoseEstimator", 
    "FocusAnalyzer",
    "VideoProcessor",
    "Visualizer",
    "Logger"
]
