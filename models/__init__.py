from .attention import ANN, DANet, OCRNet
from .base01 import BaseModel_01
from .common import Benchmark
from .encnet import ENCNet
from .fcn import FCN, CCNet, DeepLabV3, PSPNet
from .psanet import PSANet

BENCHMARK_HEADS = {
    "ann": ANN,
    "ccnet": CCNet,
    "danet": DANet,
    "deeplabv3": DeepLabV3,
    "encnet": ENCNet,
    "fcn": FCN,
    "ocrnet": OCRNet,
    "psanet": PSANet,
    "pspnet": PSPNet,
}

# 自定义模型沿用前几个 Stage 的构造函数和单个 logits 张量接口。
MODEL_REGISTRY = {**BENCHMARK_HEADS, "base01": BaseModel_01}


def build_model(config):
    model = config["model"]
    dataset = config["dataset"]
    name = model["name"]
    cls = MODEL_REGISTRY[name]
    if name in BENCHMARK_HEADS:
        return Benchmark(cls, dataset["out_channels"], model["pretrained"], hrnet=name == "ocrnet")
    return cls(in_channels=dataset["in_channels"], out_channels=dataset["out_channels"])
