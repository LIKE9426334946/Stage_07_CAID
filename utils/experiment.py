import csv
from pathlib import Path

import torch
import yaml


def read_config(path, root=None):
    base = path.resolve().parent
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    dataset["root"] = str(root.resolve() if root else base / dataset["root"])
    train = config["training"]
    train["output_dir"] = str(base / train["output_dir"])
    return config


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
