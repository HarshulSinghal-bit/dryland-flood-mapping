import json

import pytest

from dryflood.splits import leave_one_flood_out, save_splits

todo = pytest.mark.xfail(raises=NotImplementedError, strict=False)
FLOODS = ["C", "A", "B", "E", "D", "A"]


@todo
def test_example_from_the_docstring():
    splits = leave_one_flood_out(FLOODS)
    assert splits["A"] == {"train": ["D", "E"], "val": ["B", "C"], "test": ["A"]}
    assert splits["E"] == {"train": ["C", "D"], "val": ["A", "B"], "test": ["E"]}


@todo
def test_every_flood_is_tested_once_and_never_leaks():
    splits = leave_one_flood_out(FLOODS)
    assert sorted(splits) == ["A", "B", "C", "D", "E"]
    for flood, parts in splits.items():
        assert parts["test"] == [flood]
        everything = parts["train"] + parts["val"] + parts["test"]
        assert sorted(everything) == ["A", "B", "C", "D", "E"]  # nothing lost or repeated


@todo
def test_number_of_validation_floods_can_change():
    assert leave_one_flood_out(FLOODS, n_val=1)["E"]["val"] == ["A"]


def test_save(tmp_path):
    save_splits({"A": {"test": ["A"]}}, tmp_path / "s.json")
    assert json.loads((tmp_path / "s.json").read_text()) == {"A": {"test": ["A"]}}
