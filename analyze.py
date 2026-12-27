"""在原始图像与标注上计算 CAID 论文式 (1)–(3)，不使用训练增强。"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from utils.caid import CAID
from utils.experiment import read_config, save_csv
from utils.metrics import shoreline


def image_statistics(image, mask):
    water = mask != 0
    hue = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 0]
    return {
        "wba": water.mean(),
        "slr": 2 * cv2.countNonZero(shoreline(water)) / sum(water.shape),
        "mwh": hue[water].mean() if water.any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description="统计 CAID 的水体占比、岸线长度比和水体平均色相")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset-root", "--root", type=Path)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = read_config(args.config, args.dataset_root)
    output = Path(config["training"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "val", "test") if args.split == "all" else (args.split,):
        data = CAID(config["dataset"], split)
        for index, name in enumerate(tqdm(data.ids, desc=split, disable=None)):
            stats = image_statistics(*data.read_pair(index))
            rows.append({"split": split, "id": name, **stats})
    path = output / f"statistics_{args.split}.csv"
    save_csv(path, rows)
    print(f"{len(rows)} images | {path}")


if __name__ == "__main__":
    main()
