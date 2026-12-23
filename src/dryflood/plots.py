"""Pictures for looking at tiles and results."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .tiles import S2_BANDS, VH, Tile, read

LABEL_COLOURS = ListedColormap(["#9a9a9a", "#efe6d5", "#1f6fb4"])  # no data, land, water


def stretch(image: np.ndarray) -> np.ndarray:
    """Scale to 0-1 between the 2nd and 98th percentile."""
    low, high = np.nanpercentile(image, [2, 98])
    return np.clip((image - low) / max(high - low, 1e-6), 0, 1)


def false_colour(s2: np.ndarray) -> np.ndarray:
    """Shortwave infrared, near-infrared, red: water looks dark blue or black."""
    return np.dstack([stretch(s2[S2_BANDS.index(b)]) for b in ("B12", "B8", "B4")])


def show_tiles(tiles: list[Tile], pred=None):
    """One row per tile: radar, optical, label and, if given, a prediction."""
    titles = ["Radar (VH)", "Optical (false colour)", "Label"] + (["Prediction"] if pred else [])
    size = (3.2 * len(titles), 3.2 * len(tiles))
    fig, axes = plt.subplots(len(tiles), len(titles), figsize=size, squeeze=False)
    for row, tile in zip(axes, tiles, strict=True):
        row[0].imshow(stretch(read(tile, "s1")[VH]), cmap="gray")
        row[1].imshow(false_colour(read(tile, "s2")))
        row[2].imshow(read(tile, "label"), cmap=LABEL_COLOURS, vmin=-1, vmax=1)
        if pred:
            row[3].imshow(pred(tile), cmap=LABEL_COLOURS, vmin=-1, vmax=1)
        row[0].set_ylabel(tile.name)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_scores(table, title: str):
    """Water IoU per flood, dry floods in orange. Needs a "group" column."""
    data = table.sort_values("water_iou")
    colours = ["#d97a2b" if g == "dry" else "#6b8fb3" for g in data["group"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.barh(data.index, data["water_iou"], color=colours)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Water IoU (higher is better)")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#d97a2b", "#6b8fb3")]
    ax.legend(handles, ["Dry climate", "Other"], frameon=False, loc="lower right")
    fig.tight_layout()
    return fig
