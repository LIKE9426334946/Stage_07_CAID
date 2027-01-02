# ResNet34 + U-Net 水体分割

在 CAID 仓库根目录运行。模型的源码和五组配置都在本目录里，无需另外安装模型包。训练和评估使用[仓库的统一入口](../../README.md#resnet34--u-net-实验)。

## 直接调用

```python
import torch
from models._01_BaseResNet import BaseModel, config

model = BaseModel(config.TrialConfig_04).eval()
with torch.no_grad():
    logits = model(torch.randn(1, 3, 256, 256))
print(logits.shape)  # torch.Size([1, 2, 256, 256])
```

`BaseModel` 默认随机初始化，传入 `pretrained=True` 可加载三通道 ImageNet 编码器。使用 `train.py` 训练则遵循仓库的 `model.pretrained` 配置，默认启用。

`models._01_BaseResNet.BaseModel_01()` 对应 `TrialConfig_00`。原有的 `models.base01.BaseModel_01` 是另一套 U-Net。训练时分别使用 `--model trial00` 和 `--model base01`。

## 新增实验

在 `M01_resnet.py`、`M02_decoder.py`、`M03_skip.py` 或 `M04_head.py` 添加新版本，保持现有构造参数和输入输出格式。然后在 `config.py` 里添加一个新的 `TrialConfig_XX` 字典。训练入口会自动注册为 `trialXX`，无需改动 `train.py`。为了让旧权重能按保存的模型名重建，请给新实验分配新编号。

例如，下面的配置只在第 2、1 级使用方向卷积，深层第 4、3 级和原图细化层仍使用基线的双卷积。

```python
TrialConfig_05 = TrialConfig_01 | {
    "DeepDecoder": M02_decoder.Decoder_00,
    "Refine": M02_decoder.Decoder_00,
}
```

保存后可用 `python train.py --model trial05` 训练。类似地，`DeepSkip` 可单独指定深层跳跃连接。

`Head_01` 在训练时返回 `(logits, edge_logits)`，由 `utils/losses.py` 计算交叉熵和岸线损失。在 `eval()` 下，所有配置只返回分割 logits。

## 不用数据集演示和导出

```powershell
python -m models._01_BaseResNet.model --trial 04
python -m pip install onnx onnxscript
python -m models._01_BaseResNet.model --trial 04 --onnx
```

第一条命令只做前向演示。导出时使用同一模型和输入，结果写入 `models/_01_BaseResNet/onnx/TrialConfig_04.onnx`。也可直接运行 `M02_decoder.py`、`M03_skip.py` 或 `M04_head.py` 演示并导出单个模块。
