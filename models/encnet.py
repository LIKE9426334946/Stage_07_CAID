import torch
from torch import nn

from .common import classifier, conv


class ENCNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.reduce = conv(2048, 512)
        self.project = conv(512, 512, 1)
        std = (32 * 512) ** -0.5
        self.codes = nn.Parameter(torch.empty(32, 512).uniform_(-std, std))
        self.scale = nn.Parameter(torch.empty(32).uniform_(-1, 0))
        self.norm = nn.BatchNorm1d(32)
        self.gate = nn.Sequential(nn.Linear(512, 512), nn.Sigmoid())
        self.presence = nn.Linear(512, classes)
        self.classify = classifier(classes)

    def encode(self, x):
        # 展开平方距离，避免显式构造 [B,HW,32,512] 的残差张量。
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = x.float().flatten(2).transpose(1, 2)
            dist = z.square().sum(-1, keepdim=True) + self.codes.square().sum(-1)
            dist = dist - 2 * (z @ self.codes.T)
            weights = (dist * self.scale).softmax(-1).transpose(1, 2)
            residual = weights @ z - weights.sum(-1, keepdim=True) * self.codes
        return self.norm(residual).relu().mean(1)

    def forward(self, low, high):
        x = self.reduce(high)
        vector = self.encode(self.project(x))
        x = x * (1 + self.gate(vector)[:, :, None, None])
        return {"out": self.classify(x.relu()), "presence": self.presence(vector)}
