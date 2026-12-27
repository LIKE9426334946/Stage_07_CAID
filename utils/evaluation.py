import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from .metrics import mean_scores, shoreline, shoreline_scores, water_scores


def save_prediction(directory, name, image, target, prediction):
    # 保存原始类别索引 0/1。调色板只用于查看。
    mask = Image.fromarray(prediction)
    mask.putpalette([0, 0, 0, 128, 0, 0])
    mask.save(directory / f"{name}.png")

    colors = np.array([[0, 0, 0], [190, 32, 38]], dtype=np.uint8)
    overlay = image.copy()
    gt, pred = shoreline(target) > 0, shoreline(prediction) > 0
    overlay[gt] = (0, 255, 120)
    overlay[pred] = (255, 65, 65)
    overlay[gt & pred] = (255, 235, 30)
    comparison = np.concatenate([image, colors[target], colors[prediction], overlay], axis=1)
    Image.fromarray(comparison).save(directory / f"{name}_compare.png")


@torch.inference_mode()
def evaluate(model, loader, device, *, amp, output=None, save_count=0, empty_score=1):
    """训练中只评估水体分割。独立评估时同时计算各尺度 SCR 并按需导出。"""
    model.eval()
    rows = []
    total_loss = torch.zeros((), device=device)
    pixels = 0
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)

    for images, masks, names in tqdm(loader, desc="Eval", leave=False, disable=None):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(images)
        logits = F.interpolate(logits.float(), masks.shape[-2:], mode="bilinear", align_corners=False)
        total_loss += F.cross_entropy(logits, masks.to(device, non_blocking=True), reduction="sum")
        pixels += masks.numel()
        predictions = logits.argmax(dim=1).byte().cpu().numpy()

        for name, pred, true in zip(names, predictions, masks.numpy()):
            row = {"id": name, **water_scores(pred, true)}
            if output is not None:
                row.update(shoreline_scores(pred, true, empty_score))
                if save_count < 0 or len(rows) < save_count:
                    image = loader.dataset.read_image(name)
                    save_prediction(output, name, image, true, pred)
            rows.append(row)

    return {"loss": (total_loss / pixels).item(), **mean_scores(rows)}, rows
