import unittest
from pathlib import Path

import torch

from models import MODEL_REGISTRY, build_model
from utils.experiment import read_config
from utils.losses import training_loss


class TestModels(unittest.TestCase):
    def test_forward_backward_without_downloads(self):
        config = read_config(Path(__file__).resolve().parents[1] / "config.yaml")
        torch.manual_seed(23)
        images = torch.randn(1, 3, 64, 64)
        masks = torch.randint(0, 2, (1, 64, 64))
        for name in MODEL_REGISTRY:
            with self.subTest(model=name):
                config["model"].update(name=name, pretrained=False)
                model = build_model(config)
                loss = training_loss(model, images, masks)
                self.assertTrue(loss.isfinite())
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                self.assertGreater(norm.item(), 0)
                with torch.no_grad():
                    prediction = model.eval()(images)
                self.assertEqual(prediction.shape, (1, 2, 64, 64))
                self.assertTrue(prediction.isfinite().all())
                del loss, model


if __name__ == "__main__":
    unittest.main()
