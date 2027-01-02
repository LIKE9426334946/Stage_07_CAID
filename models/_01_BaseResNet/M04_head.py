import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Head_00(nn.Module):
    """逐像素分类，返回分割 logits。"""

    def __init__(self, in_channels: int, out_channels: int = 2):
        super().__init__()
        self.seg = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.seg(x)


class Head_01(nn.Module):
    """训练时额外预测岸线，推理时只计算分割分支。"""

    def __init__(self, in_channels: int, out_channels: int = 2):
        super().__init__()
        self.seg = nn.Conv2d(in_channels, out_channels, 1)
        self.edge = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        logits = self.seg(x)
        return (logits, self.edge(x)) if self.training else logits


def boundary_loss(edge_logits: Tensor, mask: Tensor, ignore_index: int = 255) -> Tensor:
    """由 [B, H, W] 的 0/1 水体标签构造岸线，排除填充区及接触它的 3×3 窗口。"""
    water = (mask == 1).unsqueeze(1).float()
    ignored = (mask == ignore_index).unsqueeze(1).float()
    valid = F.max_pool2d(ignored, 3, stride=1, padding=1) == 0

    # 形态学梯度。一个窗口内同时出现水体和非水体，就标记为边界。
    dilation = F.max_pool2d(water, 3, stride=1, padding=1)
    erosion = -F.max_pool2d(-water, 3, stride=1, padding=1)
    edge = dilation - erosion

    # 只根据有效像素计算正类权重。纯水、纯陆地和全填充切片也可参与批处理。
    positives = (edge * valid).sum()
    negatives = ((1 - edge) * valid).sum()
    pos_weight = (negatives / positives.clamp_min(1)).clamp_min(1)
    loss = F.binary_cross_entropy_with_logits(edge_logits.float(), edge, pos_weight=pos_weight, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


if __name__ == "__main__":
    if __package__:
        from .demo import run_demo
    else:
        from demo import run_demo

    run_demo(Head_01(16, 2), torch.randn(1, 16, 256, 256))
