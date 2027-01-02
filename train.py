import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from models import MODEL_REGISTRY, build_model
from models.msbanet import MSBANet
from utils.caid import build_loader
from utils.evaluation import evaluate
from utils.experiment import read_config, select_device
from utils.losses import training_loss


def train(config):
    settings = config["training"]
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)

    device = select_device(settings["device"])
    amp = device.type == "cuda" and settings["amp"]
    train_loader = build_loader(config, "train", device, augment=True)
    val_loader = build_loader(config, "val", device)
    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=settings["learning_rate"],
        momentum=settings["momentum"],
        weight_decay=settings["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    boundary_weight = settings.get("boundary_loss_weight", 0.2)
    clip_norm = settings.get("msbanet_grad_clip_norm", 1.0) if isinstance(model, MSBANet) else None
    max_iters = settings["max_iters"]
    min_lr = settings["min_lr"]

    name = config["model"]["name"]
    output = Path(settings["output_dir"]) / f"{name}_{datetime.now():%Y%m%d-%H%M%S-%f}"
    output.mkdir(parents=True)
    (output / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(
        f"{name} | device {device} | AMP {amp} | train {len(train_loader.dataset)} "
        f"| val {len(val_loader.dataset)}\nOutputs: {output}",
        flush=True,
    )

    best_iou = -1
    loss_sum = torch.zeros((), device=device)
    interval_start = 0
    fields = ["iteration", "lr", "train_loss", "val_loss", "val_miou", "val_macc", "val_f1"]
    model.train()
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        steps = tqdm(range(1, max_iters + 1), desc="Train", unit="iter", disable=None)
        for step, (images, masks, _) in zip(steps, train_loader):
            # PolyLR 每次迭代更新，第一次用配置的初始学习率。
            factor = (1 - (step - 1) / max_iters) ** settings["power"]
            lr = min_lr + (settings["learning_rate"] - min_lr) * factor
            for group in optimizer.param_groups:
                group["lr"] = lr

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = training_loss(model, images, masks, boundary_weight=boundary_weight)
            scaler.scale(loss).backward()
            if clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()

            if step % settings["val_interval"] and step != max_iters:
                continue

            val, _ = evaluate(model, val_loader, device, amp=amp)
            model.train()
            train_loss = loss_sum.item() / (step - interval_start)
            interval_start = step
            loss_sum.zero_()
            row = {"iteration": step, "lr": lr, "train_loss": train_loss}
            row.update({f"val_{key}": value for key, value in val.items()})
            writer.writerow(row)
            stream.flush()

            checkpoint = {
                "iteration": step,
                "model_state_dict": model.state_dict(),
                "validation": val,
                "config": config,
            }
            torch.save(checkpoint, output / "last.pt")
            if val["miou"] > best_iou:
                best_iou = val["miou"]
                torch.save(checkpoint, output / "best.pt")
            tqdm.write(
                f"Iter {step}/{max_iters} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} "
                f"| mIoU {val['miou']:.4f} | mAcc {val['macc']:.4f} | F1 {val['f1']:.4f}"
            )
    return output


def main():
    parser = argparse.ArgumentParser(description="训练 CAID 水体分割模型")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--dataset-root", "--root", type=Path)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--val-interval", type=int)
    args = parser.parse_args()

    config = read_config(args.config, args.dataset_root)
    if args.model:
        config["model"]["name"] = args.model
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    for key in ("device", "batch_size", "max_iters", "val_interval"):
        value = getattr(args, key)
        if value is not None:
            config["training"][key] = value
    train(config)


if __name__ == "__main__":
    main()
