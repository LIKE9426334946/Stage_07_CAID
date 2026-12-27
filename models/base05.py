"""base04 前增加两层沿输入通道滑动的卷积。"""

from torch import Tensor, nn

from .base04 import BaseModel_04


class SpectralSlidingConv(nn.Module):
    """沿 RGB 通道轴滑动，保留输入的空间尺寸与通道数。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        # 保留 MADOS 的 7→3 结构。RGB 实验可把第一层窗口设为 3。
        self.conv_in = nn.Conv3d(1, 1, (kernel_size, 1, 1), padding=(kernel_size // 2, 0, 0), bias=False)
        self.activation = nn.GELU()
        self.conv3 = nn.Conv3d(1, 1, (3, 1, 1), padding=(1, 0, 0), bias=False)

    def forward(self, x: Tensor) -> Tensor:
        bands = x.unsqueeze(1)  # [B, 3, H, W] -> [B, 1, 3, H, W]
        bands = self.activation(self.conv_in(bands))
        return x + self.conv3(bands).squeeze(1)


class BaseModel_05(BaseModel_04):
    def __init__(
        self, in_channels=3, out_channels=2, *, decoder_channels=128, heads=4, spectral_kernel_size=7
    ):
        super().__init__(in_channels, out_channels, decoder_channels=decoder_channels, heads=heads)
        self.spectral = SpectralSlidingConv(spectral_kernel_size)

    def forward(self, image: Tensor) -> Tensor:
        return super().forward(self.spectral(image))
