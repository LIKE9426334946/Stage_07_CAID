"""保留 base05 的通道滑动卷积，在解码器 MSTB 中使用 GroupNorm。"""

from .base05 import BaseModel_05
from .base06 import use_mstb_group_norm


class BaseModel_07(BaseModel_05):
    def __init__(
        self, in_channels=3, out_channels=2, *, decoder_channels=128, heads=4, spectral_kernel_size=7
    ):
        super().__init__(
            in_channels,
            out_channels,
            decoder_channels=decoder_channels,
            heads=heads,
            spectral_kernel_size=spectral_kernel_size,
        )
        use_mstb_group_norm(self)
