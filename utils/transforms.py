import random

import cv2
import numpy as np


def photometric_distortion(image):
    """随机调整亮度、对比度、饱和度和色相，保持标签不变。"""

    def contrast(x):
        return np.clip(x * random.uniform(0.5, 1.5), 0, 255).astype(np.uint8)

    if random.random() < 0.5:
        image = np.clip(image.astype(np.float32) + random.uniform(-32, 32), 0, 255).astype(np.uint8)
    order = random.choice(("before", "after", None, None))
    if order == "before":
        image = contrast(image)
    saturation = random.random() < 0.5
    hue = random.random() < 0.5
    if saturation or hue:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        if saturation:
            hsv[..., 1] = contrast(hsv[..., 1])
        if hue:
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + random.randrange(-18, 18)) % 180
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return contrast(image) if order == "after" else image


def train_transform(image, mask, size, scale_range, max_class_ratio):
    side = int(size * random.uniform(*scale_range))
    image = cv2.resize(image, (side, side), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)

    # 最多尝试 10 次，尽量让一个裁剪块同时包含陆地和水体。
    if side > size:
        for _ in range(10):
            y, x = random.randint(0, side - size), random.randint(0, side - size)
            crop = mask[y : y + size, x : x + size]
            water = crop.mean()
            if max(water, 1 - water) < max_class_ratio:
                break
        image, mask = image[y : y + size, x : x + size], crop

    if random.random() < 0.5:
        image, mask = cv2.flip(image, 1), cv2.flip(mask, 1)
    return photometric_distortion(image), mask
