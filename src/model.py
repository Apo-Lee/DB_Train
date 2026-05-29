"""模型定义模块 - ResNet34 / VGG16 / AlexNet (含正则化)"""

import torch
import torch.nn as nn
from torchvision.models import resnet34


# ============================================================
# 1. ResNet34 (from torchvision, 3ch input adapted to 1ch)
# ============================================================

def create_resnet34(num_classes: int, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    """创建 ResNet34 分类模型

    Args:
        num_classes: 输出类别数 (1404)
        pretrained: 是否使用 ImageNet 预训练权重
        dropout: 全连接层前的 Dropout 概率

    Returns:
        ResNet34 模型
    """
    model = resnet34(weights=None)

    # 修改第一层: 原始是 3x7x7, 改为 1x7x7 适配灰度图
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    # 修改最后一层全连接层，加入 Dropout
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )

    return model


# ============================================================
# 2. VGG16 (custom implementation for 1ch input, with BN)
# ============================================================

class VGG16(nn.Module):
    """VGG16 单通道版本 (含 BatchNorm 正则化)

    输入: [B, 1, H, W] 灰度图
    输出: [B, num_classes]

    结构: 13 个卷积层 + BatchNorm + 3 个全连接层 + Dropout
    """

    def __init__(self, num_classes: int = 1404, dropout: float = 0.5) -> None:
        super().__init__()

        # 卷积层: 2+2+3+3+3 = 13 个卷积，每层后接 BN
        self.features = nn.Sequential(
            # Block 1: 1x64x64 -> 64x64x64
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 64x32x32

            # Block 2: 64x32x32 -> 128x32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 128x16x16

            # Block 3: 128x16x16 -> 256x16x16
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 256x8x8

            # Block 4: 256x8x8 -> 512x8x8
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 512x4x4

            # Block 5: 512x4x4 -> 512x4x4
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 512x2x2
        )

        # 全连接层
        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 * 2, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)          # [B, 1, 64, 64] -> [B, 512, 2, 2]
        x = torch.flatten(x, 1)       # [B, 512*2*2=2048]
        x = self.classifier(x)        # [B, num_classes]
        return x


def create_vgg16(num_classes: int, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    """创建 VGG16 分类模型

    Args:
        num_classes: 输出类别数
        pretrained: 保留参数以兼容接口（单通道模型无ImageNet预训练）
        dropout: Dropout 概率
    """
    return VGG16(num_classes=num_classes, dropout=dropout)


# ============================================================
# 3. AlexNet (custom implementation for 1ch input, with BN)
# ============================================================

class AlexNet(nn.Module):
    """AlexNet 单通道版本 (含 BatchNorm 正则化)

    输入: [B, 1, H, W] 灰度图
    输出: [B, num_classes]

    原始结构适配 64x64 输入:
    - 5 个卷积层 (含 BN)
    - 3 个全连接层 (含 Dropout)
    """

    def __init__(self, num_classes: int = 1404, dropout: float = 0.5) -> None:
        super().__init__()

        # 卷积层
        self.features = nn.Sequential(
            # Conv1: 1x64x64 -> 64x15x15 (kernel=11, stride=4, pad=2)
            nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # -> 64x7x7

            # Conv2: 64x7x7 -> 192x7x7 (kernel=5, pad=2)
            nn.Conv2d(64, 192, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # -> 192x3x3

            # Conv3: 192x3x3 -> 384x3x3 (kernel=3, pad=1)
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),

            # Conv4: 384x3x3 -> 256x3x3 (kernel=3, pad=1)
            nn.Conv2d(384, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Conv5: 256x3x3 -> 256x3x3 (kernel=3, pad=1)
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # -> 256x1x1
        )

        # 全连接层
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 1 * 1, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)          # [B, 1, 64, 64] -> [B, 256, 1, 1]
        x = torch.flatten(x, 1)       # [B, 256]
        x = self.classifier(x)        # [B, num_classes]
        return x


def create_alexnet(num_classes: int, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    """创建 AlexNet 分类模型

    Args:
        num_classes: 输出类别数
        pretrained: 保留参数以兼容接口（单通道模型无ImageNet预训练）
        dropout: Dropout 概率
    """
    return AlexNet(num_classes=num_classes, dropout=dropout)
