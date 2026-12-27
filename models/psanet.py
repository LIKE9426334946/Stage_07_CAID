import torch
from torch import nn

from .common import classifier, conv, resize


def relative_indices(height, width, device):
    """将每对位置的相对坐标映射到 97×97 掩码中的通道。"""
    p = torch.arange(height * width, device=device)
    y, x = p // width, p % width
    dy = y[:, None] - y[None, :] + 48
    dx = x[:, None] - x[None, :] + 48
    outside = (dy < 0) | (dy >= 97) | (dx < 0) | (dx >= 97)
    return (dy * 97 + dx).masked_fill(outside, 0), outside


class PSABranch(nn.Module):
    def __init__(self, distribute):
        super().__init__()
        self.distribute = distribute
        self.reduce = conv(2048, 512, 1)
        self.scores = nn.Sequential(conv(512, 512, 1), nn.Conv2d(512, 97 * 97, 1, bias=False))

    def forward(self, x, size, index, outside):
        x = resize(self.reduce(x), size)
        scores = self.scores(x).flatten(2)
        # collect 的列对应中心像素，distribute 交换发送与接收位置。
        weights = scores.gather(1, index.expand(x.size(0), -1, -1))
        weights = weights.masked_fill(outside, 0)
        if self.distribute:
            weights = weights.transpose(1, 2)
        return (x.flatten(2) @ weights.softmax(dim=1)).reshape_as(x)


class PSANet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.collect = PSABranch(distribute=False)
        self.distribute = PSABranch(distribute=True)
        self.project = nn.Sequential(
            nn.Conv2d(1024, 2048, 1, padding=1, bias=False), nn.BatchNorm2d(2048), nn.ReLU()
        )
        self.fuse = nn.Sequential(conv(4096, 512), classifier(classes))

    def forward(self, low, high):
        size = (high.shape[2] // 2, high.shape[3] // 2)
        index, outside = relative_indices(*size, high.device)
        features = [branch(high, size, index, outside) for branch in (self.collect, self.distribute)]
        context = resize(self.project(torch.cat(features, 1)), high.shape[-2:])
        return {"out": self.fuse(torch.cat((high, context), dim=1))}
