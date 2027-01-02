from torch import Tensor, nn


class BasicBlock(nn.Module):
    """主分支做两次卷积，捷径分支在尺寸或通道变化时做投影。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + identity)


class ResNet34(nn.Module):
    # 与 forward 返回的 stem、e1、e2、e3、e4 一一对应。
    out_channels = (64, 64, 128, 256, 512)

    def __init__(self, in_channels: int = 3, pretrained: bool = False):
        super().__init__()
        c0, c1, c2, c3, c4 = self.out_channels
        self.conv1 = nn.Conv2d(in_channels, c0, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(c0)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(c0, c1, blocks=3, stride=1)
        self.layer2 = self._make_layer(c1, c2, blocks=4, stride=2)
        self.layer3 = self._make_layer(c2, c3, blocks=6, stride=2)
        self.layer4 = self._make_layer(c3, c4, blocks=3, stride=2)

        if pretrained:
            from torchvision.models import ResNet34_Weights

            if in_channels != 3:
                raise ValueError("加载 ImageNet 权重时请使用 3 通道 RGB 输入")
            weights = ResNet34_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
            weights.pop("fc.weight")
            weights.pop("fc.bias")
            self.load_state_dict(weights, strict=True)
        else:
            for layer in self.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _make_layer(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_channels, out_channels, stride)]
        for _ in range(blocks - 1):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        stem = self.relu(self.bn1(self.conv1(x)))  # [B,  64, 256, 256]
        e1 = self.layer1(self.maxpool(stem))  # [B,  64, 128, 128]
        e2 = self.layer2(e1)  # [B, 128,  64,  64]
        e3 = self.layer3(e2)  # [B, 256,  32,  32]
        e4 = self.layer4(e3)  # [B, 512,  16,  16]
        return stem, e1, e2, e3, e4
