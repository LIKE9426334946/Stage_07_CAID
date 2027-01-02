import torch
from torch.nn import functional as F

from models._01_BaseResNet import BaseModel, boundary_loss
from models.common import Benchmark, resize

from .caid import IGNORE_INDEX


def training_loss(model, images, masks, *, boundary_weight=0.2):
    if not isinstance(model, Benchmark):
        output = model(images)
        if isinstance(model, BaseModel) and isinstance(output, tuple):
            logits, edges = output
            segmentation = F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX)
            return segmentation + boundary_weight * boundary_loss(edges, masks, ignore_index=IGNORE_INDEX)
        return F.cross_entropy(output, masks, ignore_index=IGNORE_INDEX)

    outputs = model(images, return_aux=True)
    loss = 0.0
    for name, logits in outputs.items():
        if name == "presence":
            # ENCNet 的语义编码分支预测图中是否出现各类别，不统计填充区。
            classes = torch.arange(logits.size(1), device=masks.device)
            present = (masks.flatten(1)[:, :, None] == classes).any(dim=1)
            loss = loss + 0.2 * F.binary_cross_entropy_with_logits(logits, present.float())
        else:
            # DANet 的空间、通道两个分支与主分支都使用权重 1。
            weight = 0.4 if name == "aux" else 1.0
            logits = resize(logits, masks.shape[-2:])
            loss = loss + weight * F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX)
    return loss
