"""Find and read Sen1Floods11 tiles.

Files are named EVENT_CHIPID_LAYER.tif, for example Bolivia_103757_S2Hand.tif.
Files are found by name, so the folder layout does not matter.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import yaml

NO_DATA = -1
VV, VH = 0, 1  # band order in the radar files
# Band order in the 13-band optical files
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

LAYERS = {
    "s1": "S1Hand",
    "s2": "S2Hand",
    "label": "LabelHand",
    "permanent": "JRCWaterHand",
}
REQUIRED = ("s1", "s2", "label")


@dataclass(frozen=True)
class Tile:
    event: str
    chip: str
    paths: dict

    @property
    def name(self) -> str:
        return f"{self.event}_{self.chip}"


def load_events(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def find_tiles(data_dir: str | Path, events: dict | None = None) -> list[Tile]:
    """Return every tile that has radar, optical and label files, sorted by name."""
    found: dict[tuple[str, str], dict] = {}
    for layer, suffix in LAYERS.items():
        for path in Path(data_dir).rglob(f"*_{suffix}.tif"):
            if path.name.startswith("."):
                continue  # macOS "._" copies
            event, chip = path.name.removesuffix(f"_{suffix}.tif").rsplit("_", 1)
            found.setdefault((event, chip), {})[layer] = path

    if not found:
        raise FileNotFoundError(f"No Sen1Floods11 tiles under {data_dir}")
    incomplete = [f"{e}_{c}" for (e, c), p in found.items() if any(r not in p for r in REQUIRED)]
    if incomplete:
        raise ValueError(f"{len(incomplete)} tiles lack a required layer, e.g. {incomplete[:3]}")
    if events is not None:
        unknown = {e for e, _ in found} - set(events)
        if unknown:
            raise ValueError(f"Floods missing from the events file: {sorted(unknown)}")
    return [Tile(e, c, found[(e, c)]) for e, c in sorted(found)]


def read(tile: Tile, layer: str) -> np.ndarray:
    """Read a layer. Images are (bands, rows, cols); label and permanent are (rows, cols)."""
    with rasterio.open(tile.paths[layer]) as src:
        array = src.read()
    return array[0] if layer in ("label", "permanent") else array.astype("float32")


def centre(tile: Tile) -> tuple[float, float]:
    """Latitude and longitude of the tile's centre."""
    with rasterio.open(tile.paths["label"]) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            raise ValueError(f"{tile.name}: expected EPSG:4326, found {src.crs}")
        box = src.bounds
    return (box.bottom + box.top) / 2, (box.left + box.right) / 2
