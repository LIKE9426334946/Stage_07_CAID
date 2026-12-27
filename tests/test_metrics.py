import unittest

import numpy as np

from analyze import image_statistics
from utils.metrics import mean_scores, shoreline, shoreline_scores, water_scores


def vertical_coast(column):
    mask = np.zeros((17, 20), np.uint8)
    mask[:, column:] = 1
    return mask


class TestCAIDMetrics(unittest.TestCase):
    def test_water_average_is_per_image(self):
        pred = np.array([[1, 1], [0, 0]])
        true = np.array([[1, 0], [1, 0]])
        row = water_scores(pred, true)
        self.assertEqual(row, {"iou": 1 / 3, "acc": 0.5, "f1": 0.5})
        second = water_scores(true, true)
        self.assertAlmostEqual(mean_scores([row, second])["miou"], 2 / 3)

    def test_empty_sets(self):
        land = np.zeros((17, 20), np.uint8)
        water = np.ones_like(land)
        self.assertEqual(water_scores(land, land), {"iou": 0, "acc": 1, "f1": 0})
        self.assertEqual(set(shoreline_scores(water, land).values()), {1})
        self.assertEqual(set(shoreline_scores(land, land, empty_score=0).values()), {0})
        self.assertEqual(set(shoreline_scores(vertical_coast(8), land).values()), {0})

    def test_shift_at_native_resolution(self):
        true = vertical_coast(8)
        self.assertEqual(np.count_nonzero(shoreline(true)), 15)
        radii = {"scr": 0, "scr_4n": 1, "scr_8n": 1, "scr_24n": 2, "scr_48n": 3}
        for shift in range(5):
            pred = 255 * vertical_coast(8 + shift)
            scores = shoreline_scores(pred, true)
            self.assertEqual(scores, {k: float(shift <= r) for k, r in radii.items()})

    def test_direction_and_diagonals(self):
        true = np.zeros((21, 21), np.uint8)
        true[6:15, 6:15] = 1
        pred = np.zeros_like(true)
        pred[7:14, 7:14] = 1
        a, b = shoreline_scores(pred, true), shoreline_scores(true, pred)
        self.assertLess(a["scr_4n"], a["scr_8n"])
        self.assertGreater(a["scr_8n"], b["scr_8n"])
        self.assertAlmostEqual(a["scr_8n"], 2 * 32 / (32 + 24))

    def test_statistics(self):
        image = np.zeros((4, 4, 3), np.uint8)
        image[:, 2:, 2] = 255
        mask = image[:, :, 2] > 0
        self.assertEqual(image_statistics(image, mask), {"wba": 0.5, "slr": 0.5, "mwh": 120})
        self.assertIsNone(image_statistics(image, np.zeros_like(mask))["mwh"])


if __name__ == "__main__":
    unittest.main()
