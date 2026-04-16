import torch
import torch.nn as nn
from torchvision import models


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation 注意力模块
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)   # [B, C]
        y = self.fc(y).view(b, c, 1, 1)   # [B, C, 1, 1]
        return x * y


class ExpressionResNet50(nn.Module):
    """
    基于预训练 ResNet50 + SE 注意力模块 的表情识别模型
    输出5类表情：
    distracted / focused / neutral / tired / yawning
    """

    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()

        # 兼容不同 torchvision 版本
        try:
            if pretrained:
                backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            else:
                backbone = models.resnet50(weights=None)
        except Exception:
            backbone = models.resnet50(pretrained=pretrained)

        # 取出 ResNet50 主干前面的层
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # 在最后高层特征后加入 SE 模块
        self.se = SEBlock(channels=2048, reduction=16)

        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)      # [B, 64, ...]
        x = self.layer1(x)    # [B, 256, ...]
        x = self.layer2(x)    # [B, 512, ...]
        x = self.layer3(x)    # [B, 1024, ...]
        x = self.layer4(x)    # [B, 2048, ...]

        x = self.se(x)        # 加注意力

        x = self.avgpool(x)   # [B, 2048, 1, 1]
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x