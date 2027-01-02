# Stage_07_CAID

用 PyTorch 在 CAID 上做水体二分类和岸线定位。默认训练 CCNet，按验证集水体 mIoU 保存最佳权重，单独运行 `evaluate.py` 评估测试集。论文的九种基线、Stage_04_MADOS 的 `base01` 至 `base07`、`example` 和 ResNet34 + U-Net 的五组实验共用同一套数据、训练和评估代码。

## 开始训练

先安装适合本机的 PyTorch 与 torchvision。在仓库根目录运行以下命令。

```powershell
python -m pip install -r requirements.txt
python train.py --model ccnet --dataset-root "D:/04_Datasets/07_CAID/CAID"
```

`--root` 和 `--dataset-root` 等价。把路径写入 `config.yaml` 的 `dataset.root` 后，直接运行 `python train.py` 即可。YAML 中的相对路径以配置文件所在目录为准，命令行路径以当前工作目录为准。

数据根目录直接包含以下文件。清单每行一个无扩展名的 ID，程序按原划分读取。

| 文件 | 内容 |
|---|---|
| `JPEGImages/img_17887.png` | 500×500 RGB 航片，目录名为 JPEGImages，实际样本为 PNG |
| `SegmentationClass/img_17887.png` | 单通道或索引 PNG，0 为陆地，非零映射为水体 1 |
| `ImageSets/Segmentation/train.txt` | 14,482 张训练图 |
| `ImageSets/Segmentation/val.txt` | 3,103 张验证图 |
| `ImageSets/Segmentation/test.txt` | 3,104 张测试图 |

若本地原图已转成 JPG，把 `dataset.image_suffix` 改为 `.jpg`。训练阶段只访问 train 和 val，测试集留到选好权重以后。

## 切换模型

| `--model` | 编码器 | 主要实现 |
|---|---|---|
| `ccnet`、`fcn`、`deeplabv3`、`pspnet` | ResNet-50 v1c，输出步长 8 | `models/fcn.py` |
| `ann`、`danet` | ResNet-50 v1c，输出步长 8 | `models/attention.py` |
| `encnet` | ResNet-50 v1c，输出步长 8 | `models/encnet.py` |
| `psanet` | ResNet-50 v1c，输出步长 8 | `models/psanet.py` |
| `ocrnet` | HRNet-W18 | `models/attention.py` |
| `base01` | 手写 U-Net，与 Stage_04 和 Stage_06 的基线结构一致 | `models/base01.py` |
| `base02` | 手写 ResNet-18 + U-Net 解码器 | `models/base02.py` |
| `base03` | torchvision ResNet-18 + MSBANet，支持 ImageNet 预训练 | `models/base03.py` |
| `base04` | 手写 ResNet-18 + MSBANet，随机初始化 | `models/base04.py` |
| `base05` | 在 base04 前增加两层通道滑动卷积 | `models/base05.py` |
| `base06` | 将 base04 解码器的 MSTB 改用 GroupNorm | `models/base06.py` |
| `base07` | 将 base05 解码器的 MSTB 改用 GroupNorm | `models/base07.py` |
| `trial00` 至 `trial04` | ResNet34 + U-Net，支持 ImageNet 预训练和岸线辅助监督 | [models/_01_BaseResNet](models/_01_BaseResNet/) |
| `example` | 轻量编码器与解码器，用于快速检查训练流程 | `models/example.py` |

```powershell
python train.py --model encnet --batch-size 2
python train.py --model ccnet --no-pretrained
python train.py --model base03 --no-pretrained
python train.py --model base04
python train.py --model base07 --batch-size 2
```

论文基线通过 OpenMMLab 加载 ImageNet 编码器权重，`base03` 使用 torchvision 的 ResNet-18 权重。`trial00` 至 `trial04` 使用 torchvision 的 ResNet-34 权重。可用 `--no-pretrained` 关闭预训练。其余 Stage 模型均从随机初始化开始。评估直接从 checkpoint 重建网络。

### ResNet34 + U-Net 实验

训练时传 `--model trialXX`，也可以把同名的值写到 `config.yaml` 的 `model.name`。例如，`trial00` 是 ResNet34 基线，原来的 `base01` 仍是手写 U-Net。

| 训练参数 | 配置 | 相对基线的改动 |
|---|---|---|
| `trial00` | `TrialConfig_00` | 双卷积解码、直接拼接、像素分类 |
| `trial01` | `TrialConfig_01` | 方向卷积解码器 |
| `trial02` | `TrialConfig_02` | 跳跃连接增强浅层细节 |
| `trial03` | `TrialConfig_03` | 增加岸线辅助监督 |
| `trial04` | `TrialConfig_04` | 同时应用以上三项改动 |

```powershell
python train.py --model trial00
python train.py --model trial04 --batch-size 2
python evaluate.py --checkpoint "runs/trial04_时间/best.pt" --split test
```

`trial03` 和 `trial04` 在训练时将分割交叉熵与岸线损失加权相加。`training.boundary_loss_weight` 默认是 0.2。岸线标签从二分类掩码生成，排除触及填充区的 3×3 窗口。验证和测试只使用分割输出，沿用原来的 mIoU 和 SCR 计算方式。

如需直接调用 Python 类、增加实验或导出 ONNX，参见[模块用法](models/_01_BaseResNet/README.md)。

### MADOS 模型在 CAID 上的用法

迁移自 [Stage_04_MADOS 的模型目录](https://github.com/LIKE9426334946/Stage_04_MADOS/tree/239d1103a154a78089456f130d4d0437f244dece/models)。沿用 CAID 的 3 通道 RGB 输入和 2 通道分类头。数据集负责 RGB 标准化，编码器不再重复处理。MADOS 的 11 波段、15 类整网权重与当前输入层和分类头的形状不同，训练时请使用 CAID 配置。

`base03` 至 `base07` 共用 `models/msbanet.py` 中的多尺度注意力、动态多尺度卷积、差异引导融合和边界细化模块。可按下表对比通道滑动卷积和归一化方法。GroupNorm 只替换四个 MSTB 中的八处 BatchNorm，编码器保持不变。

| 输入处理 | MSTB 使用 BatchNorm | MSTB 使用 GroupNorm |
|---|---|---|
| 直接输入标准化 RGB | `base04` | `base06` |
| 先做通道滑动卷积 | `base05` | `base07` |

`base05` 和 `base07` 默认保留 MADOS 的 7→3 滑动窗口。RGB 只有三个通道，第一层窗口最外侧的两个位置始终落在补零区，因此这两个权重从数据得到的梯度为零。把 `config.yaml` 中的 `model.spectral_kernel_size` 改成 `3` 即可做 3→3 对照实验。窗口沿通道轴移动，空间核均为 1×1。评估时会从权重文件恢复训练时使用的窗口大小。

`base03` 至 `base07` 沿用本项目的 SGD 和 PolyLR。为减少大梯度引起的训练发散，默认把这五个模型的梯度总范数裁剪到 1.0，混合精度训练先还原梯度再裁剪。若要复现未裁剪的对照组，可以设置 `training.msbanet_grad_clip_norm: null`。其他模型不受此设置影响。

添加自定义网络时，沿用 `base01` 的 `in_channels, out_channels` 构造参数，在 `models/__init__.py` 的 `MODEL_REGISTRY` 中注册，返回形状为 `[B, 2, H, W]` 的原始 logits。

## 训练设置

- 默认 20,000 次迭代，每 500 次验证，最后一次迭代也会验证。每批 4 张，SGD 初始学习率 0.01、动量 0.9、权重衰减 0.0005，按 PolyLR 衰减，指数 0.9、下限 0.0001。
- `utils/transforms.py` 同步缩放图像和标签，随机裁剪至 512×512，尽量将单类比例控制在 75% 以下，再随机水平翻转。只对 RGB 做颜色扰动。缩放后尺寸不足时，归一化图像补 0，标签补 255，损失忽略填充区。
- `utils/losses.py` 使用主分支交叉熵。论文基线额外使用权重 0.4 的辅助监督，DANet 还监督两条注意力分支，ENCNet 加入权重 0.2 的类别存在性损失。验证损失只计算主分支。
- 使用单卡 PyTorch 和 timm 编码器，解码头按作者公开配置实现。自动选择 CUDA 或 CPU，CUDA 默认启用混合精度。使用普通 BatchNorm，单样本全局池化分支使用已有运行统计量。与原 MMSegmentation 的多卡同步归一化、批量大小和随机过程可能存在差异。

每次运行写入独立的 `runs/模型名_时间/`，其中 `config.yaml` 保存实际配置，`metrics.csv` 记录迭代数、学习率、区间平均训练损失和验证指标。`best.pt` 按最高 `val_miou` 选取，`last.pt` 保存最近一次验证的权重。两个文件都包含 `model_state_dict`、迭代数、验证结果和配置。

## 测试与岸线指标

将下方的目录替换为训练时打印的输出目录。数据移动后可再传 `--root`。

```powershell
python evaluate.py --checkpoint "runs/ccnet_时间/best.pt" --split test
python evaluate.py --checkpoint "runs/ccnet_时间/best.pt" --split val --save-predictions 0
```

验证和测试将 RGB 缩放至 512×512，保留原始标签。将 logits 双线性插值回原始 500×500 后再取 argmax。所有指标均逐图计算，再对图像等权平均。

| 指标 | 计算方式 |
|---|---|
| mIoU | 水体为正类，逐图计算 TP / (TP + FP + FN) |
| mAcc | 逐图计算分类正确的像素比例 |
| F1 / Dice | 逐图计算 2TP / (2TP + FP + FN) |
| mSCR | 真实与预测岸线重合像素数的两倍，除以两条岸线的总像素数 |
| mSCR-4N / 8N / 24N / 48N | 分别用十字形、3×3、5×5、7×7 邻域扩张预测岸线，再与真实岸线求交。分母使用原始长度 |

`utils/metrics.py` 先把二值图转为 0/255，使用 Canny 阈值 100、200 提取岸线，再清空最外圈像素。按论文式 (9)，宽松指标只扩张预测岸线，因此个别图像的宽松 SCR 可能大于 1，代码保留公式原值。

- 两图都无水体时，IoU 和 F1 采用作者测试脚本的约定，记 0。
- 两图都无岸线时，论文规定 SCR 记 1。若需沿用作者 Notebook 在此处的取值，评估时传入 `--empty-shoreline-score 0`。只有一方存在岸线时，各项 SCR 都为 0。

评估结果在权重旁的 `test_best/` 等目录。评估一次前向同时完成计分和导出。

| 文件 | 内容 |
|---|---|
| `metrics.csv` | 样本数、迭代数、空岸线约定、损失和全部平均指标 |
| `per_image.csv` | 每张图的 ID 和 8 个分数 |
| `summary.csv` | 全集均值与各折均值的最小、最大值。按清单顺序等分 10 组，少于 10 张时每张一组。论文未给出每折 ID |
| `predictions/*.png` | 0/1 索引预测图，附带黑红调色板 |
| `predictions/*_compare.png` | 原图、真值、预测、岸线叠加。绿色为真值，红色为预测，黄色为重合部分 |

`--save-predictions` 只控制导出数量。默认 12，0 关闭图片导出，-1 保存全部样本。所有样本都参与评估。

## 数据统计和测试

```powershell
python analyze.py --root "D:/04_Datasets/07_CAID/CAID" --split all
python -m unittest discover -s tests -v
```

`analyze.py` 在原图上计算论文式 (1)–(3)，输出 `runs/statistics_all.csv`。WBA 为水体面积占比，SLR 为去除图像外框后的岸线像素数乘 2 再除以图像高宽之和，MWH 为水体像素的 OpenCV HSV 色相均值（0–179），全陆地图留空。统计脚本独立于训练。

## 参考

- Wang 等，[Descriptor: Coastal Aerial Imagery Dataset for Shoreline Segmentation (CAID)](https://doi.org/10.1109/IEEEDATA.2025.3599116)，IEEE Data Descriptions，2025。
- [CAID 官方数据](https://doi.org/10.5281/zenodo.15330911) · [核对目录与样本使用的公开镜像](https://huggingface.co/datasets/nadavo11/caid)
- [作者训练配置](https://github.com/lubyant/CAID/tree/0f9ace49f59b809f2d6390927d035ab8872b4bcc/my_model) · [作者测试脚本](https://github.com/lubyant/CAID/blob/0f9ace49f59b809f2d6390927d035ab8872b4bcc/TestParamsAnalysis.ipynb)
- [MMSegmentation 解码头](https://github.com/open-mmlab/mmsegmentation/tree/main/mmseg/models/decode_heads) · [OpenMMLab 权重映射](https://github.com/open-mmlab/mmengine/blob/main/mmengine/hub/openmmlab.json)
