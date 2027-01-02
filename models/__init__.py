from functools import partial

from ._01_BaseResNet import config as resnet_config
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


def _build_trial(trial, in_channels=3, out_channels=2, *, pretrained=False):
    # 延迟导入，保留 python -m models._01_BaseResNet.model 的单独演示入口。
    from ._01_BaseResNet import BaseModel

    return BaseModel(trial, in_channels, out_channels, pretrained=pretrained)


# TrialConfig_00 对应 trial00。注册时只绑定配置，不创建网络或下载权重。
RESNET_TRIALS = {
    "trial" + key.removeprefix("TrialConfig_"): partial(_build_trial, trial)
    for key, trial in vars(resnet_config).items()
    if key.startswith("TrialConfig_")
}

MODEL_REGISTRY = {
    **BENCHMARK_HEADS,
    **RESNET_TRIALS,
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
    if name == "base03" or name in RESNET_TRIALS:
        kwargs["pretrained"] = model["pretrained"]
    if name in ("base05", "base07"):
        kwargs["spectral_kernel_size"] = model.get("spectral_kernel_size", 7)
    return cls(in_channels=dataset["in_channels"], out_channels=dataset["out_channels"], **kwargs)
