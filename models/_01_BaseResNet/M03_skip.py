import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Skip_00(nn.Module):
    """将深层特征上采样至浅层尺寸，再按通道拼接。"""

    def __init__(self, deep_channels: int):
        super().__init__()  # 与其他版本保持相同接口，直接拼接无需参数。

    def forward(self, deep: Tensor, skip: Tensor) -> Tensor:
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((deep, skip), dim=1)


class Skip_01(nn.Module):
    """用深层特征控制浅层细节的增强幅度。"""

    def __init__(self, deep_channels: int):
        super().__init__()
        self.gate = nn.Conv2d(deep_channels, 1, 1)

    def forward(self, deep: Tensor, skip: Tensor) -> Tensor:
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        weight = torch.sigmoid(self.gate(deep))  # [B, 1, H, W]

        smooth = F.avg_pool2d(skip, 3, stride=1, padding=1, count_include_pad=False)
        enhanced = skip + weight * (skip - smooth)
        return torch.cat((deep, enhanced), dim=1)


if __name__ == "__main__":
    if __package__:
        from .demo import run_demo
    else:
        from demo import run_demo

    deep = torch.randn(1, 512, 8, 8)
    skip = torch.randn(1, 256, 16, 16)
    run_demo(Skip_01(512), deep, skip)
