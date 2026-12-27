from .attention import ANN, DANet, OCRNet
from .base01 import BaseModel_01
from .base02 import BaseModel_02
from .base03 import BaseModel_03
from .base04 import BaseModel_04
from .base05 import BaseModel_05
from .base06 import BaseModel_06
from .base07 import BaseModel_07
from .common import Benchmark
from .encnet import ENCNet
from .example import ExampleModel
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
MODEL_REGISTRY = {
    **BENCHMARK_HEADS,
    "example": ExampleModel,
    "base01": BaseModel_01,
    "base02": BaseModel_02,
    "base03": BaseModel_03,
    "base04": BaseModel_04,
    "base05": BaseModel_05,
    "base06": BaseModel_06,
    "base07": BaseModel_07,
}


def build_model(config):
    model = config["model"]
    dataset = config["dataset"]
    name = model["name"]
    cls = MODEL_REGISTRY[name]
    if name in BENCHMARK_HEADS:
        return Benchmark(cls, dataset["out_channels"], model["pretrained"], hrnet=name == "ocrnet")
    kwargs = {}
    if name == "base03":
        kwargs["pretrained"] = model["pretrained"]
    if name in ("base05", "base07"):
        kwargs["spectral_kernel_size"] = model.get("spectral_kernel_size", 7)
    return cls(in_channels=dataset["in_channels"], out_channels=dataset["out_channels"], **kwargs)
