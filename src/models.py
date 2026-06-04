"""
模型定义。

支持：
1. tiny_cnn：小型 CNN，适合一键演示，不需要下载权重。
2. resnet18：真实数据推荐。
3. efficientnet_b0：真实数据可选，通常效果较好。
4. mobilenet_v3_small：轻量模型，适合部署方向。
"""

import torch.nn as nn
import torchvision.models as tv_models


SUPPORTED_MODELS = ["tiny_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_small"]


class ConvBNReLU(nn.Module):
    """卷积 + BN + ReLU 基础模块。"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TinyFlowerCNN(nn.Module):
    """
    轻量 CNN 分类模型。

    输入：[B, 3, H, W]
    输出：[B, num_classes]
    """
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(3, 16, stride=2),
            ConvBNReLU(16, 32, stride=2),
            ConvBNReLU(32, 64, stride=2),
            ConvBNReLU(64, 128, stride=2),
            ConvBNReLU(128, 128, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """创建模型并替换分类头。"""
    model_name = model_name.lower()

    if model_name == "tiny_cnn":
        return TinyFlowerCNN(num_classes)

    if model_name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    raise ValueError(f"不支持的模型：{model_name}")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """冻结迁移学习模型主干，只训练分类头。"""
    if model_name == "tiny_cnn":
        return

    for p in model.parameters():
        p.requires_grad = False

    if model_name == "resnet18":
        for p in model.fc.parameters():
            p.requires_grad = True
    elif model_name in ["efficientnet_b0", "mobilenet_v3_small"]:
        for p in model.classifier.parameters():
            p.requires_grad = True


def count_parameters(model: nn.Module):
    """统计总参数量和可训练参数量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
