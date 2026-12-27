"""CAID 的编码器、辅助分割头和通用卷积。"""

import timm
import torch
from torch import nn
from torch.nn import functional as F


class DecoderBatchNorm(nn.BatchNorm2d):
    def forward(self, x):
        # batch_size=1 时全局池化只剩一个值，这一层改用已有统计量。
        if self.training and x.numel() == x.size(1):
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, eps=self.eps
            )
        return super().forward(x)


def conv(in_channels, out_channels, kernel=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            padding=kernel // 2 * dilation,
            dilation=dilation,
            bias=False,
        ),
        DecoderBatchNorm(out_channels),
        nn.ReLU(inplace=True),
    )


def classifier(classes, channels=512):
    return nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(channels, classes, 1))


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def build_encoder(hrnet, pretrained):
    if hrnet:
        encoder = timm.create_model(
            "hrnet_w18", features_only=True, feature_location="", out_indices=(1, 2, 3, 4)
        )
        filename = "hrnetv2_w18-00eb2006.pth"
    else:
        encoder = timm.create_model("resnet50c", features_only=True, output_stride=8, out_indices=(3, 4))
        filename = "resnet50_v1c-2cccc1ad.pth"

    if pretrained:
        state = torch.hub.load_state_dict_from_url(
            f"https://download.openmmlab.com/pretrain/third_party/{filename}",
            map_location="cpu",
            check_hash=True,
            weights_only=True,
        )
        # timm 将 ResNetV1c 的深层 stem 拆成 conv1 和 bn1，去掉分类头后严格加载。
        if not hrnet:
            state = {
                k.replace("stem.7.", "bn1.").replace("stem.", "conv1."): v
                for k, v in state["state_dict"].items()
            }
        encoder.load_state_dict({k: state[k] for k in encoder.state_dict()})
    return encoder


class Benchmark(nn.Module):
    def __init__(self, head, classes, pretrained, hrnet=False):
        super().__init__()
        self.encoder = build_encoder(hrnet, pretrained)
        self.head = head(classes)
        # OCRNet 自带第一级分割头，其余模型在 ResNet 的第三阶段做辅助监督。
        self.aux_head = None if hrnet else nn.Sequential(conv(1024, 256), classifier(classes, 256))

    def forward(self, images, return_aux=False):
        features = self.encoder(images)
        outputs = self.head(*features)
        if return_aux:
            if self.aux_head is not None:
                outputs["aux"] = self.aux_head(features[0])
            return outputs
        return resize(outputs["out"], images.shape[-2:])
