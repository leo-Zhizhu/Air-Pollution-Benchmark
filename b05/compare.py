"""Prepare a label-free handoff and score an external 60-month forecast."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import FIELDS
from .run import metrics, read


def export_history(db, pol, out):
    hist, _ = read(db, pol, 2011, 2020)
    out.mkdir(parents=True, exist_ok=False)
    hist.to_csv(out / "history.csv.gz")
    blank = pd.DataFrame(
        index=hist.index,
        columns=pd.period_range("2021-01", "2025-12", freq="M").astype(str),
    )
    blank.to_csv(out / "prediction_template.csv")


def compare(db, pol, path):
    target, _ = read(db, pol, 2021, 2025)
    pred = pd.read_csv(
        path, dtype={"city": str}, index_col="city", keep_default_na=False
    )
    if (
        not pred.index.is_unique
        or set(pred.index) != set(target.index)
        or not pred.columns.equals(target.columns)
    ):
        raise ValueError(
            "Provide one row per city with exactly the template's month columns"
        )
    aligned = pred.loc[target.index].to_numpy(dtype=float)
    if not np.isfinite(aligned).all():
        raise ValueError("Need numeric forecasts for every month and city")
    mae, rmse, bias = metrics(target.values, aligned.clip(min=0))
    return pd.DataFrame(
        {
            "pollutant": pol,
            "year": range(2021, 2026),
            "mae": mae,
            "rmse": rmse,
            "bias": bias,
            "city_count": len(pred),
            "clipped": (aligned < 0).reshape(len(pred), 5, 12).sum((0, 2)),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "score"])
    parser.add_argument("db", type=Path)
    parser.add_argument(
        "location",
        type=Path,
        help="New folder for export, completed prediction CSV for score",
    )
    parser.add_argument("--pollutant", choices=FIELDS, default="PM2.5")
    a = parser.parse_args()
    if a.mode == "export":
        export_history(a.db, a.pollutant, a.location)
    else:
        print(compare(a.db, a.pollutant, a.location).to_csv(index=False), end="")
