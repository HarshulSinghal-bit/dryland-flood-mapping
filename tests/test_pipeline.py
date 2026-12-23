from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dryflood.baseline import run_e0, threshold_water
from dryflood.climate import climate_class, climate_table, group_floods
from dryflood.features import mndwi, ndvi, ndwi
from dryflood.plots import plot_scores, show_tiles
from dryflood.tiles import S2_BANDS, find_tiles, load_events, read

EVENTS = Path(__file__).parents[1] / "configs" / "events.yaml"
todo = pytest.mark.xfail(raises=NotImplementedError, strict=False)


def test_events_file_lists_eleven_floods():
    assert len(load_events(EVENTS)) == 11


def test_find_and_read(data_dir):
    tiles = find_tiles(data_dir, load_events(EVENTS))
    assert [t.name for t in tiles] == ["Mekong_2", "Pakistan_1"]
    assert read(tiles[0], "s1").shape == (2, 32, 32)
    assert read(tiles[0], "label").shape == (32, 32)


def test_mac_shadow_files_are_skipped(data_dir):
    (data_dir / "S1Hand" / "._Mekong_2_S1Hand.tif").write_bytes(b"x")
    assert len(find_tiles(data_dir)) == 2


def test_missing_layer_is_an_error(data_dir):
    (data_dir / "S2Hand" / "Mekong_2_S2Hand.tif").unlink()
    with pytest.raises(ValueError, match="Mekong_2"):
        find_tiles(data_dir)


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_tiles(tmp_path)


def test_climate_of_known_places():
    assert climate_class(25.75, 71.4).startswith("B")  # Barmer
    assert not climate_class(26.1, 91.7).startswith("B")  # Guwahati


def test_floods_are_grouped_by_climate(data_dir):
    groups = group_floods(climate_table(find_tiles(data_dir)))["group"]
    assert groups.to_dict() == {"Mekong": "other", "Pakistan": "dry"}


def test_half_arid_is_not_dry():
    table = pd.DataFrame({"event": ["X", "X"], "class": ["BWh", "Aw"]})
    assert group_floods(table).loc["X", "group"] == "other"


def test_threshold_treats_missing_radar_as_land():
    s1 = np.array([[[0, 0, 0]], [[-30, -10, np.nan]]], "float32")
    assert threshold_water(s1, -20).tolist() == [[1, 0, 0]]


def test_indices_have_the_right_sign():
    s2 = np.zeros((13, 1, 1), "float32")
    s2[S2_BANDS.index("B3")], s2[S2_BANDS.index("B8")] = 3, 1  # brighter green: water
    assert ndwi(s2).item() == pytest.approx(0.5)
    assert mndwi(s2).item() == 1
    assert ndvi(s2).item() == 1
    assert ndwi(np.zeros((13, 1, 1))).item() == 0


@todo
def test_e0_shows_the_sand_problem(data_dir):
    events = load_events(EVENTS)
    table = run_e0(find_tiles(data_dir, events), events)
    assert table.loc["Mekong", "water_iou"] == 1
    assert table.loc["Pakistan", "water_iou"] == pytest.approx(496 / 752)
    assert table.loc["Mekong", "false_water"] == 0


def test_figures_draw(data_dir):
    tiles = find_tiles(data_dir)
    assert len(show_tiles(tiles, pred=lambda t: read(t, "label")).axes) == 8
    table = pd.DataFrame({"water_iou": [0.2, 0.8], "group": ["dry", "other"]}, index=["P", "M"])
    assert plot_scores(table, "t").axes
