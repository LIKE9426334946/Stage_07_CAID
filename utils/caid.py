from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import train_transform

IGNORE_INDEX = 255


class CAID(Dataset):
    def __init__(self, dataset, split, augment=False):
        self.root = Path(dataset["root"])
        self.cfg = dataset
        self.augment = augment
        listing = self.root / "ImageSets" / "Segmentation" / f"{split}.txt"
        self.ids = listing.read_text(encoding="utf-8-sig").split()
        self.mean = np.array(dataset["mean"], np.float32)
        self.std = np.array(dataset["std"], np.float32)

    def __len__(self):
        return len(self.ids)

    def read_image(self, name):
        with Image.open(self.root / "JPEGImages" / (name + self.cfg["image_suffix"])) as src:
            return np.array(src.convert("RGB"))

    def read_pair(self, index):
        name = self.ids[index]
        image = self.read_image(name)
        with Image.open(self.root / "SegmentationClass" / f"{name}.png") as src:
            mask = (np.asarray(src) != 0).astype(np.uint8)
        return image, mask

    def __getitem__(self, index):
        image, mask = self.read_pair(index)
        size = self.cfg["image_size"]
        if self.augment:
            image, mask = train_transform(
                image, mask, size, self.cfg["scale_range"], self.cfg["max_class_ratio"]
            )
        else:
            # 验证和测试只缩放 RGB，保留原始标签用于 500×500 岸线定位。
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)

        image = (image - self.mean) / self.std
        pad = size - image.shape[0]
        if pad:
            image = cv2.copyMakeBorder(image, 0, pad, 0, pad, cv2.BORDER_CONSTANT, value=0)
            mask = cv2.copyMakeBorder(mask, 0, pad, 0, pad, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)

        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask).long(), self.ids[index]


def shuffled_indices(length, seed):
    """按迭代次数训练，跨轮次补齐 batch，每轮重新洗牌。"""
    rng = torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(length, generator=rng).tolist()


def build_loader(config, split, device, augment=False):
    train = config["training"]
    dataset = CAID(config["dataset"], split, augment)
    return DataLoader(
        dataset,
        batch_size=train["batch_size"] if augment else config["evaluation"]["batch_size"],
        sampler=shuffled_indices(len(dataset), train["seed"]) if augment else None,
        num_workers=train["num_workers"],
        persistent_workers=train["num_workers"] > 0,
        pin_memory=device.type == "cuda",
    )
