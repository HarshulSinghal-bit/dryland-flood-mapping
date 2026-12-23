"""E0: call a pixel water if its VH radar signal is below the flood's threshold.

Each threshold comes from the dataset's authors, who set it per flood from that flood's
own radar image. E0 therefore sees the test flood's radar, though never its labels.
"""

import numpy as np
import pandas as pd

from .metrics import false_water_rate, iou, pixel_counts
from .tiles import VH, Tile, read


def threshold_water(s1: np.ndarray, vh_threshold: float) -> np.ndarray:
    """Pixels with no radar value become "not water", so every labelled pixel is still scored."""
    vh = np.nan_to_num(s1[VH], nan=np.inf)
    return (vh < vh_threshold).astype("uint8")


def score_by_flood(tiles: list[Tile], predict) -> pd.DataFrame:
    """Score any model. predict(tile) must return a 0/1 array the size of the label."""
    totals: dict[str, dict] = {}
    for tile in tiles:
        counts = pixel_counts(predict(tile), read(tile, "label"))
        row = totals.setdefault(tile.event, {"tiles": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0})
        row["tiles"] += 1
        for key, value in counts.items():
            row[key] += int(value)
    table = pd.DataFrame.from_dict(totals, orient="index").rename_axis("event")
    table["water_iou"] = [iou(r.tp, r.fp, r.fn) for r in table.itertuples()]
    table["false_water"] = [false_water_rate(r.fp, r.tn) for r in table.itertuples()]
    return table


def run_e0(tiles: list[Tile], events: dict) -> pd.DataFrame:
    return score_by_flood(
        tiles, lambda t: threshold_water(read(t, "s1"), events[t.event]["vh_threshold"])
    )
