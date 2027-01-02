from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from . import config
    from .M04_head import boundary_loss
    from .demo import run_demo
else:
    import config
    from M04_head import boundary_loss
    from demo import run_demo


class BaseModel(nn.Module):
    """按配置组装 U-Net。四级解码依次融合编码器从深到浅的特征。"""

    def __init__(
        self,
        config: dict[str, type[nn.Module]],
        in_channels: int = 3,
        out_channels: int = 2,
        *,
        pretrained: bool = False,
    ):
        super().__init__()
        Encoder = config["Encoder"]
        Decoder = config["Decoder"]
        Skip = config["Skip"]
        Head = config["Head"]

        # 默认各层使用同一版本，做分层实验时可单独覆盖。
        DeepDecoder = config.get("DeepDecoder", Decoder)
        DeepSkip = config.get("DeepSkip", Skip)
        Refine = config.get("Refine", Decoder)

        self.encoder = Encoder(in_channels, pretrained=pretrained)
        c0, c1, c2, c3, c4 = self.encoder.out_channels

        self.skip4 = DeepSkip(c4)
        self.decoder4 = DeepDecoder(c4 + c3, c3)
        self.skip3 = DeepSkip(c3)
        self.decoder3 = DeepDecoder(c3 + c2, c2)

        self.skip2 = Skip(c2)
        self.decoder2 = Decoder(c2 + c1, c1)
        self.skip1 = Skip(c1)
        self.decoder1 = Decoder(c1 + c0, 32)

        self.refine = Refine(32, 16)
        self.head = Head(16, out_channels)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        image_size = x.shape[-2:]
        stem, e1, e2, e3, e4 = self.encoder(x)

        # 以 ResNet34 和 512×512 输入为例。每一级先上采样、拼接，再解码。
        d4 = self.decoder4(self.skip4(e4, e3))  # [B, 256,  32,  32]
        d3 = self.decoder3(self.skip3(d4, e2))  # [B, 128,  64,  64]
        d2 = self.decoder2(self.skip2(d3, e1))  # [B,  64, 128, 128]
        d1 = self.decoder1(self.skip1(d2, stem))  # [B,  32, 256, 256]

        full = F.interpolate(d1, size=image_size, mode="bilinear", align_corners=False)
        return self.head(self.refine(full))  # 分割输出 [B, out_channels, H, W]


class BaseModel_01(BaseModel):
    """保留旧训练脚本的基线构造方式和权重键名。"""

    def __init__(self, in_channels: int = 3, out_channels: int = 2, *, pretrained: bool = False):
        super().__init__(config.TrialConfig_00, in_channels, out_channels, pretrained=pretrained)


def main():
    import argparse
    import torch

    trials = {
        key.removeprefix("TrialConfig_"): value
        for key, value in vars(config).items()
        if key.startswith("TrialConfig_")
    }
    parser = argparse.ArgumentParser(description="演示 ResNet34 + U-Net 水体分割")
    parser.add_argument("--trial", choices=trials, default="00", help="实验编号")
    parser.add_argument("--pretrained", action="store_true", help="加载 ImageNet 编码器权重")
    parser.add_argument("--onnx", action="store_true", help="导出所选实验的推理图")
    args = parser.parse_args()

    trial = trials[args.trial]
    print("模块组合", *(module.__name__ for module in trial.values()))
    model = BaseModel(trial, pretrained=args.pretrained)
    x = torch.randn(1, 3, 256, 256)
    run_demo(model, x, trial=args.trial, export=args.onnx)


if __name__ == "__main__":
    main()
