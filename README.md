# Five-year surface pollution hindcasts

Can a city forecast made at the end of 2020 anticipate its average pollution level in 2025?

This repository runs eight comparisons on monthly city series. Each method predicts 60 months without updates. Annual scores give each city one vote. The default target is PM2.5. PM10, NO2, SO2, CO and O3 are separate experiments.

See [methods and evidence](docs/methods.md) for the scientific choices. All inputs, fitted weights, results and team documents stay outside the public tree.

## Run from a small panel

Use Python 3.11. On macOS, a LightGBM installation that reports a missing OpenMP runtime may require `brew install libomp`. The code imports Torch before LightGBM.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

A private SQLite panel is required for real runs. The tests use generated examples. With the panels under `private/data`, write new results to a fresh folder. Training refuses to overwrite an existing pollutant directory.

```sh
python -m b05.run fit private/data/weighted.sqlite runs/repeat/weighted --pollutants PM2.5 PM10 NO2 SO2 CO O3
python -m b05.run score private/data/weighted.sqlite runs/repeat/weighted --pollutants PM2.5 PM10 NO2 SO2 CO O3
python -m b05.run fit private/data/dominant.sqlite runs/repeat/dominant
python -m b05.run score private/data/dominant.sqlite runs/repeat/dominant
python -m b05.check private/data runs/repeat
```

Omit the pollutant list to run just PM2.5. The second spatial definition is optional. The check reads each run and its matching database, reloads fitted states, independently aggregates years, checks the scores and assembles `table_b05.csv`. For PM2.5 it also resamples countries to check geographic sensitivity.

## Build a panel from monthly maps

Supply a directory or ZIP with the 30 files named `pollution_YYYY_H1.npz` and `pollution_YYYY_H2.npz` for 2011–2025. The reader expects six monthly CAMS EAC4 maps per file, a 241 × 480 grid, channel names, concentration units in ug m-3 and validity masks. See [prepare.py](b05/prepare.py) for the exact schema. It never loads pickles.

A roster is a CSV with `city,lat,lon,weight`. Use one row per city for a center point or several positively weighted rows for an area. Weight defaults to one. The optional footprint step builds this CSV from an existing zipped collection of checksummed city archives with grid coordinates in each record. It reads only geometry from each array.

```sh
mkdir -p private/data
# Skip if you already have a roster
python -m b05.prepare footprint /path/to/payload.zip private/data/footprints.csv
python -m b05.prepare extract /path/to/maps private/data/footprints.csv --output private/data/weighted.sqlite
python -m b05.prepare extract /path/to/maps private/data/footprints.csv --dominant --output private/data/dominant.sqlite
```

The main SQLite table is `monthly(city, month, pollutant, value)`. Dates use YYYY-MM. The tables `meta` and `inputs` record units, the spatial rule, roster checksum and input hashes. The weighted option normalizes weights within each city. The dominant option takes the most frequent cell, breaking ties by grid row then column. Longitudes wrap through zero. A missing selected cell, invalid unit or incomplete city causes a failure.

## Compare a new method

```sh
python -m b05.compare export private/data/weighted.sqlite runs/input/PM2.5
python -m b05.compare score private/data/weighted.sqlite runs/predictions.csv
```

Only pass the exported history and blank template to the forecaster. Keep the database with the evaluator. Fill the copy of the template using one row per city and 60 monthly values in the same unit. Do not use realized future weather, emissions, labels or future-derived normalization. The scorer aligns by city ID, validates months, rejects missing data, clips negative concentrations to zero and prints annual errors. Add `--pollutant NO2` to both commands for a different substance.

## What to retain

Each run folder contains all monthly predictions in `forecasts.npz`, annual predictions and reference means in `annual.csv.gz`, individual and summarized scores, training metadata in `run.json` and replayable model states in `models/`. The JSON timings include fitting, saving states and forecasting. They are wall-clock observations on the run machine. No source data or fitted states are distributed here.

## Open the offline comparison

After verifying scores, run `python -m b05.viewer runs/repeat` and open `runs/repeat/overview.html`. It includes only aggregate results. Prior references in `earlier_references.csv` compare 1, 3 and 5 years of same-month history at an earlier cutoff (end of 2015), as a separate robustness check. Empty neural count fields in the main table mean that the method has no equivalent neural parameter count.
