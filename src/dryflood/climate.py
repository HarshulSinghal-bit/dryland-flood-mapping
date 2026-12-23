"""Decide which floods are "dry", by a rule fixed before any of our models ran.

Rule: look up the Koppen-Geiger climate class at the centre of each tile. A flood
is dry if more than half of its tiles are in an arid class (any class starting with B).

Map: Rubel et al. (2017), doi:10.1127/metz/2016/0816, read through the kgcpy package.
"""

import pandas as pd

from .tiles import Tile, centre

DRY_SHARE = 0.5


def climate_class(lat: float, lon: float) -> str:
    from kgcpy import lookupCZ

    return str(lookupCZ(lat, lon))


def climate_table(tiles: list[Tile]) -> pd.DataFrame:
    rows = []
    for tile in tiles:
        lat, lon = centre(tile)
        zone = climate_class(lat, lon)
        rows.append({"event": tile.event, "tile": tile.name, "lat": lat, "lon": lon, "class": zone})
    return pd.DataFrame(rows)


def group_floods(table: pd.DataFrame) -> pd.DataFrame:
    """One row per flood: tile count, share of arid tiles, and the dry / other group."""
    arid = table["class"].str.startswith("B")
    out = arid.groupby(table["event"]).agg(tiles="size", arid_share="mean")
    out["group"] = ["dry" if share > DRY_SHARE else "other" for share in out["arid_share"]]
    return out
