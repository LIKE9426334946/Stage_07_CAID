"""FCN、CCNet、DeepLabV3 和 PSPNet 的解码头。"""

import torch
from torch import nn

from .common import classifier, conv, resize


class FCN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.reduce = conv(2048, 512)
        self.refine = conv(512, 512)
        self.fuse = nn.Sequential(conv(2048 + 512, 512), classifier(classes))

    def context(self, x):
        return x

    def forward(self, low, high):
        x = self.refine(self.context(self.reduce(high)))
        return {"out": self.fuse(torch.cat((high, x), dim=1))}


class CrissCrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Conv2d(512, 64, 1)
        self.key = nn.Conv2d(512, 64, 1)
        self.value = nn.Conv2d(512, 512, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        q, k, v = self.query(x), self.key(x), self.value(x)
        # 每个位置对同列、同行的 H+W-1 个位置做一次联合 softmax。
        h = x.shape[2]
        col = torch.einsum("bchw,bciw->bhwi", q, k)
        row = torch.einsum("bchw,bchj->bhwj", q, k)
        diagonal = torch.eye(h, dtype=torch.bool, device=x.device)[:, None, :]
        col = col.masked_fill(diagonal, -torch.inf)
        probs = torch.cat((col, row), dim=-1).softmax(dim=-1)
        y = torch.einsum("bhwi,bciw->bchw", probs[..., :h], v)
        y = y + torch.einsum("bhwj,bchj->bchw", probs[..., h:], v)
        return x + self.gamma * y


class CCNet(FCN):
    def __init__(self, classes):
        super().__init__(classes)
        self.cca = CrissCrossAttention()

    def context(self, x):
        return self.cca(self.cca(x))


class DeepLabV3(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), conv(2048, 512, 1))
        self.aspp = nn.ModuleList(
            [conv(2048, 512, 1)] + [conv(2048, 512, dilation=d) for d in (12, 24, 36)]
        )
        self.fuse = nn.Sequential(conv(5 * 512, 512), classifier(classes))

    def forward(self, low, high):
        features = [resize(self.pool(high), high.shape[-2:])]
        features.extend(branch(high) for branch in self.aspp)
        return {"out": self.fuse(torch.cat(features, 1))}


class PSPNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.pyramid = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(scale), conv(2048, 512, 1)) for scale in (1, 2, 3, 6)
        )
        self.fuse = nn.Sequential(conv(2048 + 4 * 512, 512), classifier(classes))

    def forward(self, low, high):
        pyramid = [resize(branch(high), high.shape[-2:]) for branch in self.pyramid]
        return {"out": self.fuse(torch.cat([high, *pyramid], 1))}
