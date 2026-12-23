import math

import numpy as np
import pytest

from dryflood.metrics import false_water_rate, iou, pixel_counts

# Until a function is written its tests show as "xfailed". Once written, they must pass.
todo = pytest.mark.xfail(raises=NotImplementedError, strict=False)


@todo
def test_counts_each_kind_of_pixel():
    pred = np.array([[1, 1, 0], [0, 0, 1]])
    label = np.array([[1, 0, 1], [0, 0, 1]])
    assert pixel_counts(pred, label) == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}


@todo
def test_no_data_pixels_are_ignored():
    pred = np.array([1, 0, 1, 0])
    label = np.array([-1, -1, 1, 0])
    assert pixel_counts(pred, label) == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


@todo
def test_unsigned_predictions_do_not_overflow():
    pred = np.ones((300, 300), "uint8")
    label = np.ones((300, 300), "int16")
    assert pixel_counts(pred, label)["tp"] == 90_000


@todo
def test_iou_known_answer():
    assert iou(tp=2, fp=1, fn=1) == pytest.approx(0.5)


@todo
def test_iou_perfect_and_worst():
    assert iou(tp=5, fp=0, fn=0) == 1
    assert iou(tp=0, fp=3, fn=0) == 0


@todo
def test_iou_without_any_water_is_undefined():
    assert math.isnan(iou(tp=0, fp=0, fn=0))


def test_false_water_rate():
    assert false_water_rate(fp=1, tn=3) == 0.25
    assert math.isnan(false_water_rate(fp=0, tn=0))
