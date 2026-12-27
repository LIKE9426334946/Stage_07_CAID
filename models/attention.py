"""ANN、DANet 与 OCRNet。特征图中维度顺序为 [B,C,H,W]。"""

import torch
from torch import nn
from torch.nn import functional as F

from .common import classifier, conv, resize


def attend(query, key, value, scale=None):
    """Q 保持空间分辨率，K/V 的最后一维是可供查询的位置。"""
    q = query.flatten(2).transpose(1, 2)
    k = key.flatten(2).transpose(1, 2)
    v = value.flatten(2).transpose(1, 2)
    context = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], scale=scale)
    return context[:, 0].transpose(1, 2).unflatten(2, query.shape[-2:])


def pyramid(x):
    levels = [F.adaptive_avg_pool2d(x, s).flatten(2) for s in (1, 3, 6, 8)]
    return torch.cat(levels, dim=2)


class AsymmetricAttention(nn.Module):
    def __init__(self, channels, source_channels, shared=False):
        super().__init__()
        self.query = conv(channels, 256, 1)
        self.key = self.query if shared else conv(source_channels, 256, 1)
        self.value = nn.Conv2d(source_channels, 256, 1)
        self.project = nn.Conv2d(256, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        self.fuse = conv(channels * 2, channels, 1)
        if not shared:
            self.fuse = self.fuse[:-1]  # 跨层融合不接 ReLU

    def forward(self, x, source):
        context = attend(self.query(x), pyramid(self.key(source)), pyramid(self.value(source)))
        return self.fuse(torch.cat((self.project(context), x), dim=1))


class ANN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.fusion = AsymmetricAttention(2048, 1024)
        self.reduce = nn.Sequential(nn.Dropout2d(0.1), conv(2048, 512))
        self.context = AsymmetricAttention(512, 512, shared=True)
        self.classify = classifier(classes)

    def forward(self, low, high):
        x = self.reduce(self.fusion(high, low))
        return {"out": self.classify(self.context(x, x))}


class DANet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.spatial = conv(2048, 512)
        self.query = nn.Conv2d(512, 64, 1)
        self.key = nn.Conv2d(512, 64, 1)
        self.value = nn.Conv2d(512, 512, 1)
        self.channel = conv(2048, 512)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))
        self.spatial_out = conv(512, 512)
        self.channel_out = conv(512, 512)
        self.main = classifier(classes)
        self.pam = classifier(classes)
        self.cam = classifier(classes)

    def forward(self, low, high):
        x = self.spatial(high)
        position = attend(self.query(x), self.key(x), self.value(x), scale=1.0)
        x = self.spatial_out(x + self.alpha * position)

        y = self.channel(high)
        # 通道相关性沿 4096 个位置累加，使用 FP32 防止半精度溢出。
        with torch.autocast(device_type=y.device.type, enabled=False):
            z = y.float().flatten(2)
            weights = (-(z @ z.transpose(1, 2))).softmax(-1)
            channel = (weights @ z).reshape_as(y)
        y = self.channel_out(y + self.beta * channel.to(y.dtype))
        return {"out": self.main(x + y), "pam": self.pam(x), "cam": self.cam(y)}


class OCRNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.coarse = nn.Sequential(conv(270, 270, 1), nn.Conv2d(270, classes, 1))
        self.reduce = conv(270, 512)
        self.query = nn.Sequential(conv(512, 256, 1), conv(256, 256, 1))
        self.key = nn.Sequential(conv(512, 256, 1), conv(256, 256, 1))
        self.value = conv(512, 256, 1)
        self.project = conv(256, 512, 1)
        self.fuse = nn.Sequential(conv(1024, 512, 1), nn.Conv2d(512, classes, 1))

    def forward(self, first, *others):
        features = [first] + [resize(x, first.shape[-2:]) for x in others]
        x = torch.cat(features, dim=1)
        coarse = self.coarse(x)
        x = self.reduce(x)
        # 按每个类别在空间上的概率加权，得到 [B,512,类别数,1] 的区域表示。
        weights = coarse.flatten(2).softmax(-1)
        regions = (x.flatten(2) @ weights.transpose(1, 2)).unsqueeze(-1)
        context = attend(self.query(x), self.key(regions), self.value(regions))
        return {"out": self.fuse(torch.cat((self.project(context), x), 1)), "aux": coarse}
