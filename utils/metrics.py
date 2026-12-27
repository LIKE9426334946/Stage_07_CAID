"""CAID 论文式 (4)–(10)。每张图单独计分，最后对图像等权平均。"""

import cv2
import numpy as np

NEIGHBORS = {
    "scr_4n": cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
    "scr_8n": np.ones((3, 3), np.uint8),
    "scr_24n": np.ones((5, 5), np.uint8),
    "scr_48n": np.ones((7, 7), np.uint8),
}


def water_scores(prediction, target):
    pred = prediction != 0
    true = target != 0
    tp = np.count_nonzero(pred & true)
    total = np.count_nonzero(pred) + np.count_nonzero(true)
    # 双方都无水体时沿用作者 TestParamsAnalysis.ipynb 的 IoU、F1 约定。
    return {
        "iou": tp / max(total - tp, 1),
        "acc": np.count_nonzero(pred == true) / true.size,
        "f1": 2 * tp / max(total, 1),
    }


def shoreline(mask):
    # 原始 0/1 标签需先转成 0/255，否则 Canny 的阈值会滤掉真实岸线。
    edges = cv2.Canny((mask != 0).astype(np.uint8) * 255, 100, 200)
    edges[[0, -1], :] = 0
    edges[:, [0, -1]] = 0
    return edges


def shoreline_scores(prediction, target, empty_score=1):
    pred, true = shoreline(prediction), shoreline(target)
    length = cv2.countNonZero(pred) + cv2.countNonZero(true)
    if length == 0:
        return dict.fromkeys(("scr", *NEIGHBORS), float(empty_score))

    # 式 (9) 只扩张预测岸线 S2，分母始终使用扩张前的两条岸线长度。
    def overlap(region):
        return 2 * cv2.countNonZero(true & region) / length

    scores = {"scr": overlap(pred)}
    for key, kernel in NEIGHBORS.items():
        scores[key] = overlap(cv2.dilate(pred, kernel))
    return scores


def mean_scores(rows):
    return {
        key if key == "f1" else f"m{key}": float(np.mean([row[key] for row in rows]))
        for key in rows[0]
        if key != "id"
    }
