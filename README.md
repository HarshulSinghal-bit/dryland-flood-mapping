# Dryland flood mapping

How much accuracy do satellite flood models lose in dry regions they have never seen, and what wins it back?

**Status:** just started (December 2026). No results yet.

## Why

To radar, dry smooth sand looks as dark as water, so flood maps are least reliable in dry places such as western Rajasthan. This project measures that gap on floods the model has never seen, then tests fixes: optical images, terrain, a "before" radar image, and letting the model say "not sure".

## How results are kept honest

- Each flood is held out whole: train on eight, tune on two, test on the last, for all 11.
- "Dry" is decided by a fixed rule from a published climate map (`src/dryflood/climate.py`), written before any model here was run. Published results on this dataset were already known at that point.
- The labels were made with help from optical images, so optical models have a head start.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest

hf download blumenstiel/Sen1Floods11 sen1floods11_v1_1.tar.gz --repo-type dataset --local-dir data
tar -xf data/sen1floods11_v1_1.tar.gz -C data
python scripts/run_e0.py --data data
```

## Data

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11): Bonafilia, Tellman, Anderson and Issenberg, CVPR Workshops 2020. The tiles are not included here.

Climate map: Rubel et al., 2017, [doi:10.1127/metz/2016/0816](https://doi.org/10.1127/metz/2016/0816).

## Credits

By Harshul Singhal. Claude (Anthropic) helped with project scaffolding, data loading, tests and code review.
