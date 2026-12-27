"""可加载 ImageNet 权重的 torchvision ResNet-18 编码器 + MSBANet。"""

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from .msbanet import MSBANet


class ResNet18Encoder(nn.Module):
    """返回 1/4、1/8、1/16、1/32 四级特征，输入由 CAID 数据集统一标准化。"""

    def __init__(self, in_channels: int, pretrained: bool):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        if in_channels != 3:
            conv = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    conv.weight.copy_(backbone.conv1.weight.sum(1, keepdim=True) / in_channels)
            backbone.conv1 = conv
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

    def forward(self, image: Tensor):
        x = self.stem(image)
        c1 = self.layer1(x)  # [B,  64, H/4,  W/4]
        c2 = self.layer2(c1)  # [B, 128, H/8,  W/8]
        c3 = self.layer3(c2)  # [B, 256, H/16, W/16]
        c4 = self.layer4(c3)  # [B, 512, H/32, W/32]
        return c1, c2, c3, c4


class BaseModel_03(MSBANet):
    def __init__(self, in_channels=3, out_channels=2, *, pretrained=True, decoder_channels=128, heads=4):
        super().__init__(
            ResNet18Encoder(in_channels, pretrained),
            out_channels,
            decoder_channels=decoder_channels,
            heads=heads,
        )
