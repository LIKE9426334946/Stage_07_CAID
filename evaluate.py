import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from models import build_model
from utils.caid import build_loader
from utils.evaluation import evaluate
from utils.experiment import save_csv, select_device
from utils.metrics import mean_scores


def fold_summary(rows):
    # 论文只给出十折范围，未公开每折 ID。按清单顺序分成大小尽量相同的组。
    folds = [mean_scores(group) for group in np.array_split(rows, min(10, len(rows)))]
    summary = [{"stat": "mean", **mean_scores(rows)}]
    for label, reduce in (("min", min), ("max", max)):
        summary.append({"stat": label, **{k: reduce(f[k] for f in folds) for k in folds[0]}})
    return summary


def main():
    parser = argparse.ArgumentParser(description="评估 CAID 水体分割和岸线定位")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--dataset-root", "--root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--save-predictions", type=int)
    parser.add_argument("--empty-shoreline-score", type=int, choices=[0, 1])
    args = parser.parse_args()

    cv2.setNumThreads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    config["model"]["pretrained"] = False
    if args.dataset_root:
        config["dataset"]["root"] = str(args.dataset_root.resolve())
    settings = config["evaluation"]
    for key in ("batch_size", "save_predictions", "empty_shoreline_score"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value

    device = select_device(args.device)
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    loader = build_loader(config, args.split, device)
    output = args.checkpoint.parent / f"{args.split}_{args.checkpoint.stem}"
    scores, rows = evaluate(
        model,
        loader,
        device,
        amp=device.type == "cuda" and config["training"]["amp"],
        output=output / "predictions",
        save_count=settings["save_predictions"],
        empty_score=settings["empty_shoreline_score"],
    )
    save_csv(output / "per_image.csv", rows)
    save_csv(output / "summary.csv", fold_summary(rows))
    save_csv(
        output / "metrics.csv",
        [
            {
                "iteration": checkpoint["iteration"],
                "images": len(rows),
                "empty_shoreline_score": settings["empty_shoreline_score"],
                **scores,
            }
        ],
    )
    print(
        f"{args.split} ({len(rows)} images) | " + " | ".join(f"{k} {v:.5f}" for k, v in scores.items())
    )
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
