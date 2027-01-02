from torch import Tensor, nn
from torch.nn import functional as F


class Decoder_00(nn.Module):
    """两次 3×3 卷积，保持特征图尺寸。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(x)))


class Decoder_01(nn.Module):
    """并行提取局部、水平和垂直特征，再做残差融合。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.local = nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels)
        self.horizontal = nn.Conv2d(out_channels, out_channels, (1, 7), padding=(0, 3), groups=out_channels)
        self.vertical = nn.Conv2d(out_channels, out_channels, (7, 1), padding=(3, 0), groups=out_channels)
        self.mix = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn(self.reduce(x)))
        features = self.local(x) + self.horizontal(x) + self.vertical(x)
        return x + self.mix(F.gelu(features))


if __name__ == "__main__":
    import torch

    if __package__:
        from .demo import run_demo
    else:
        from demo import run_demo

    run_demo(Decoder_01(768, 256), torch.randn(1, 768, 16, 16))
