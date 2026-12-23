"""Scores for water maps.

Pixels labelled -1 (cloud or no data) are never scored.
Counts are summed over all tiles of a flood before IoU is worked out, so a tile
with almost no water cannot swing the result.
"""

import math

import numpy as np


def pixel_counts(pred: np.ndarray, label: np.ndarray) -> dict:
    """Count true/false positives and negatives. HARSHUL WRITES THIS.

    pred:  0 = not water, 1 = water
    label: 0 = not water, 1 = water, -1 = do not score

    Return a dict of plain ints: {"tp": ..., "fp": ..., "fn": ..., "tn": ...}

    Steps:
      1. Build a mask of pixels where label is not -1, and keep only those.
      2. tp: both are 1. fp: pred is 1, label is 0. fn: pred is 0, label is 1. tn: both are 0.

    Check it with: pytest tests/test_metrics.py
    """
    keep = label != -1
    p = pred[keep]
    y = label[keep]
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def iou(tp: int, fp: int, fn: int) -> float:
    """Intersection over union for water. HARSHUL WRITES THIS.

    Of all pixels that either the map or the label calls water, what share do both call water?
    If neither has any water the score is undefined: return math.nan, not 0 or 1.

    Before coding, answer this: why is tn not an input?
    """
    if tp + fp + fn == 0:
        return math.nan
    else:
        return tp / (tp + fp + fn)


def false_water_rate(fp: int, tn: int) -> float:
    """Share of labelled dry land that the map wrongly calls water."""
    land = fp + tn
    return fp / land if land else math.nan
