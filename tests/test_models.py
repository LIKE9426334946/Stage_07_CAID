import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from models import MODEL_REGISTRY, build_model
from models._01_BaseResNet import BaseModel, boundary_loss, config as trials
from utils.caid import IGNORE_INDEX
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

    def test_resnet_trials(self):
        config = read_config(Path(__file__).resolve().parents[1] / "config.yaml")
        for index in range(5):
            name = f"trial{index:02d}"
            with self.subTest(model=name):
                trial = getattr(trials, f"TrialConfig_{index:02d}")
                config["model"].update(name=name, pretrained=False)
                model = build_model(config)
                self.assertIsInstance(model, BaseModel)
                self.assertIsInstance(model.encoder, trial["Encoder"])
                self.assertIsInstance(model.decoder1, trial["Decoder"])
                self.assertIsInstance(model.skip1, trial["Skip"])
                self.assertIsInstance(model.head, trial["Head"])

    def test_shoreline_supervision(self):
        config = read_config(Path(__file__).resolve().parents[1] / "config.yaml")
        config["model"].update(name="trial04", pretrained=False)
        model = build_model(config).train()
        images = torch.randn(1, 3, 65, 81)
        masks = torch.zeros(1, 65, 81, dtype=torch.long)
        masks[:, :, 32:64] = 1
        masks[:, :, 64:] = IGNORE_INDEX

        outputs = []
        hook = model.head.register_forward_hook(lambda module, args, result: outputs.append(result))
        loss = training_loss(model, images, masks, boundary_weight=0.35)
        hook.remove()
        (logits, edges), = outputs
        expected = F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX) + 0.35 * boundary_loss(edges, masks)
        torch.testing.assert_close(loss, expected)
        edges.retain_grad()
        loss.backward()
        self.assertGreater(edges.grad[:, :, :, 31:33].abs().sum().item(), 0)
        # 第 63 列的 3×3 窗口触及填充区，也应排除。
        self.assertEqual(edges.grad[:, :, :, 63:].count_nonzero().item(), 0)
        with torch.no_grad():
            self.assertEqual(model.eval()(images).shape, (1, 2, 65, 81))

    def test_mados_variants(self):
        config = read_config(Path(__file__).resolve().parents[1] / "config.yaml")
        for name in ("base03", "base04", "base05", "base06", "base07"):
            with self.subTest(model=name):
                config["model"].update(name=name, pretrained=False)
                model = build_model(config).eval()
                # 编码器只接收 Dataset 已经处理好的图像或滑动卷积的输出。
                image = torch.randn(1, 3, 65, 81)
                received = []
                hook = model.encoder.stem[0].register_forward_pre_hook(
                    lambda module, args, values=received: values.append(args[0])
                )
                with torch.no_grad():
                    logits = model(image)
                    expected = model.spectral(image) if name in ("base05", "base07") else image
                hook.remove()
                self.assertEqual(logits.shape, (1, 2, 65, 81))
                torch.testing.assert_close(received[0], expected, rtol=0, atol=0)
                self.assertIsInstance(model.encoder.stem[1], torch.nn.BatchNorm2d)
                norm = torch.nn.GroupNorm if name in ("base06", "base07") else torch.nn.BatchNorm2d
                for block in (model.mstb1, model.mstb2, model.mstb3, model.mstb4):
                    self.assertIsInstance(block.bn1, norm)
                    self.assertIsInstance(block.bn2, norm)

    def test_rgb_sliding_windows(self):
        config = read_config(Path(__file__).resolve().parents[1] / "config.yaml")
        for name in ("base05", "base07"):
            for kernel in (7, 3):
                with self.subTest(model=name, kernel=kernel):
                    config["model"].update(name=name, spectral_kernel_size=kernel)
                    layer = build_model(config).spectral
                    self.assertEqual(layer.conv_in.kernel_size, (kernel, 1, 1))
                    self.assertEqual(layer.conv3.kernel_size, (3, 1, 1))
                    x = torch.ones(1, 3, 4, 5)
                    torch.nn.init.ones_(layer.conv_in.weight)
                    torch.nn.init.ones_(layer.conv3.weight)
                    out = layer(x)
                    self.assertEqual(out.shape, x.shape)
                    out.sum().backward()
                    # RGB 的最大通道距离为 2，原 7 点窗口两端没有有效输入。
                    active = layer.conv_in.weight.grad.flatten().ne(0).tolist()
                    expected = [abs(i - kernel // 2) <= 2 for i in range(kernel)]
                    self.assertEqual(active, expected)


if __name__ == "__main__":
    unittest.main()
