"""Colour indices from the optical bands, used from experiment E1 onwards."""

import numpy as np

from .tiles import S2_BANDS


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    total = a + b
    return np.divide(a - b, total, out=np.zeros_like(total), where=total != 0)


def band(s2: np.ndarray, name: str) -> np.ndarray:
    return s2[S2_BANDS.index(name)].astype("float32")


def ndvi(s2: np.ndarray) -> np.ndarray:
    """High for green plants."""
    return _ratio(band(s2, "B8"), band(s2, "B4"))


def ndwi(s2: np.ndarray) -> np.ndarray:
    """High for open water, using green and near-infrared."""
    return _ratio(band(s2, "B3"), band(s2, "B8"))


def mndwi(s2: np.ndarray) -> np.ndarray:
    """High for open water, using green and shortwave infrared."""
    return _ratio(band(s2, "B3"), band(s2, "B11"))
