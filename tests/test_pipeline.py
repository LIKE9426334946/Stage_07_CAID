import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.caid import CAID, IGNORE_INDEX, build_loader
from utils.evaluation import evaluate
from utils.experiment import read_config
from utils.losses import training_loss


class WaterByRed(torch.nn.Module):
    def forward(self, images):
        red = images[:, 0:1]
        return torch.cat((-red, red), dim=1)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        listings = self.root / "ImageSets" / "Segmentation"
        listings.mkdir(parents=True)
        (self.root / "JPEGImages").mkdir()
        (self.root / "SegmentationClass").mkdir()
        self.mask = np.zeros((50, 50), np.uint8)
        self.mask[:, 25:] = 1
        for split, value in [("train", 1), ("val", 255), ("test", 1)]:
            (listings / f"{split}.txt").write_text(f"a_{split}\n", encoding="utf-8")
            image = np.zeros((50, 50, 3), np.uint8)
            image[:, :, 0] = self.mask * 255
            Image.fromarray(image).save(self.root / "JPEGImages" / f"a_{split}.png")
            Image.fromarray(self.mask * value).save(self.root / "SegmentationClass" / f"a_{split}.png")
        self.cfg = read_config(Path(__file__).resolve().parents[1] / "config.yaml", self.root)
        self.cfg["dataset"].update(image_size=64, scale_range=[0.5, 0.5])

    def test_padding_and_ignore(self):
        data = CAID(self.cfg["dataset"], "train", augment=True)
        image, mask, name = data[0]
        self.assertEqual(name, "a_train")
        self.assertEqual(image.shape, (3, 64, 64))
        self.assertEqual(mask.dtype, torch.long)
        self.assertEqual((mask != IGNORE_INDEX).sum().item(), 32 * 32)
        logits = torch.zeros(1, 2, 64, 64, requires_grad=True)
        training_loss(torch.nn.Identity(), logits, mask[None]).backward()
        self.assertEqual(logits.grad[:, :, 32:, :].abs().sum().item(), 0)
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_official_splits_and_export(self):
        device = torch.device("cpu")
        for split in ("val", "test"):
            loader = build_loader(self.cfg, split, device)
            output = self.root / "predictions"
            scores, rows = evaluate(WaterByRed(), loader, device, amp=False, output=output, save_count=1)
            self.assertEqual(rows[0]["id"], f"a_{split}")
            self.assertEqual(scores["miou"], 1)
            self.assertEqual(scores["mscr"], 1)
            with Image.open(output / f"a_{split}.png") as prediction:
                np.testing.assert_array_equal(prediction, self.mask)


if __name__ == "__main__":
    unittest.main()
