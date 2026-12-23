"""Group floods by climate, save the splits, then score E0.

Usage: python scripts/run_e0.py --data data/
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from dryflood.baseline import run_e0  # noqa: E402
from dryflood.climate import climate_table, group_floods  # noqa: E402
from dryflood.plots import plot_scores  # noqa: E402
from dryflood.splits import leave_one_flood_out, save_splits  # noqa: E402
from dryflood.tiles import find_tiles, load_events  # noqa: E402

ROOT = Path(__file__).parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=ROOT / "results", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events = load_events(ROOT / "configs" / "events.yaml")
    tiles = find_tiles(args.data, events)
    print(f"{len(tiles)} tiles from {len({t.event for t in tiles})} floods")

    groups = group_floods(climate_table(tiles))
    groups.round(3).to_csv(args.out / "climate_groups.csv")
    save_splits(leave_one_flood_out([t.event for t in tiles]), args.out / "splits.json")

    table = run_e0(tiles, events).join(groups["group"])
    table.round(4).to_csv(args.out / "e0_threshold.csv")
    plot_scores(table, "E0: radar threshold").savefig(args.out / "e0_threshold.png", dpi=150)
    print(table[["group", "tiles", "water_iou", "false_water"]].round(3).to_string())
    print("\nAverage over floods:")
    print(table.groupby("group")[["water_iou", "false_water"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
