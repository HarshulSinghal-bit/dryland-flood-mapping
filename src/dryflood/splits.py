"""Splits that keep each flood whole."""

import json
from pathlib import Path


def leave_one_flood_out(events: list[str], n_val: int = 2) -> dict:
    """Build one split per flood. HARSHUL WRITES THIS.

    For each flood in turn:
      test  = that flood only
      val   = the next n_val floods in alphabetical order, wrapping round at the end
      train = everything else

    Example with floods A, B, C, D, E and n_val=2:
      {"A": {"train": ["D", "E"], "val": ["B", "C"], "test": ["A"]}, ...}
      For test flood E, val is ["A", "B"].

    events may arrive in any order and may contain repeats. Return sorted "train" lists.
    Hint: sorted(set(events)) first, then use % for the wrap-round.

    Check it with: pytest tests/test_splits.py
    """
    raise NotImplementedError("Write leave_one_flood_out in src/dryflood/splits.py")


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(splits, indent=2) + "\n")
