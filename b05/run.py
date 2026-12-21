"""Run forecasting and scoring as separate processes."""

import argparse
import hashlib
import json
import platform
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .models import FIXED, LEARNED, SEEDS, forecast
from .prepare import FIELDS, UNIT


def read(db, pol, start, end):
    sql = "SELECT city,month,value FROM monthly WHERE pollutant=? AND month BETWEEN ? AND ?"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        meta = dict(con.execute("SELECT * FROM meta"))
        data = pd.read_sql_query(sql, con, params=(pol, f"{start}-01", f"{end}-12"))
    frame = data.pivot(index="city", columns="month", values="value").sort_index()
    dates = pd.period_range(str(start), f"{end}-12", freq="M").astype(str).tolist()
    if (
        meta["unit"] != UNIT
        or frame.columns.tolist() != dates
        or len(frame) != int(meta["cities"])
        or not np.isfinite(frame.values).all()
    ):
        raise ValueError("Incomplete or mismatched panel")
    return frame, meta


def fingerprints(x):
    return hashlib.sha256(x.to_csv().encode()).hexdigest()


def fit(db, pol, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    hist, meta = read(db, pol, 2011, 2020)
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "models"
    folder.mkdir()
    preds = {}
    runs = []
    for name in FIXED + LEARNED:
        for seed in SEEDS if name in LEARNED else [None]:
            key = name if seed is None else f"{name}_{seed}"
            t = time.perf_counter()
            pred, info = forecast(name, hist.to_numpy(copy=True), folder, seed)
            elapsed = time.perf_counter() - t
            preds[key] = pred
            runs.append(dict(key=key, model=name, seed=seed, seconds=elapsed, **info))
            print(pol, key, round(elapsed, 2), flush=True)
    dates = pd.period_range("2021-01", "2025-12", freq="M").astype(str)
    np.savez_compressed(
        out / "forecasts.npz",
        cities=np.array(hist.index.tolist()),
        months=np.array(dates.tolist()),
        **preds,
    )
    record = {
        "pollutant": pol,
        "metadata": meta,
        "history_sha256": fingerprints(hist),
        "runs": runs,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "forecast_sha256": hashlib.sha256(
            (out / "forecasts.npz").read_bytes()
        ).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")


def metrics(truth, pred):
    if truth.shape != pred.shape or truth.ndim != 2 or truth.shape[1] != 60:
        raise ValueError("Unaligned forecast")
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("Missing data")
    err = (pred - truth).reshape(len(truth), 5, 12).mean(2)
    return np.abs(err).mean(0), np.sqrt(np.square(err).mean(0)), err.mean(0)


def score(db, pol, out):
    run = json.loads((out / "run.json").read_text())
    observed, meta = read(db, pol, 2021, 2025)
    if (
        pol != run["pollutant"]
        or run["metadata"] != meta
        or run["history_sha256"] != fingerprints(read(db, pol, 2011, 2020)[0])
    ):
        raise ValueError("Data do not match training panel")
    if (
        hashlib.sha256((out / "forecasts.npz").read_bytes()).hexdigest()
        != run["forecast_sha256"]
    ):
        raise ValueError("Forecast changed")
    scores = []
    yearly = {"Reference": observed.to_numpy().reshape(-1, 5, 12).mean(2).ravel()}
    with np.load(out / "forecasts.npz", allow_pickle=False) as p:
        if (
            p["cities"].tolist() != observed.index.tolist()
            or p["months"].tolist() != observed.columns.tolist()
        ):
            raise ValueError("Misaligned cities or dates")
        for row in run["runs"]:
            pred = p[row["key"]]
            mae, rmse, bias = metrics(observed.to_numpy(), pred)
            yearly[row["key"]] = pred.reshape(-1, 5, 12).mean(2).ravel()
            for j in range(5):
                scores.append(
                    {
                        "method": row["model"],
                        "seed": row["seed"],
                        "year": 2021 + j,
                        "mae": mae[j],
                        "rmse": rmse[j],
                        "bias": bias[j],
                    }
                )
    index = pd.MultiIndex.from_product(
        [observed.index, range(2021, 2026)], names=["city", "year"]
    )
    pd.DataFrame(yearly, index=index).to_csv(out / "annual.csv.gz", float_format="%.9g")
    detail = pd.DataFrame(scores)
    detail.to_csv(out / "seed_scores.csv", index=False)
    summary = detail.groupby(["method", "year"], sort=False).agg(
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        bias=("bias", "mean"),
        mae_sd=("mae", "std"),
        rmse_sd=("rmse", "std"),
        fits=("mae", "size"),
    )
    summary.to_csv(out / "scores.csv", float_format="%.9g")
    print(summary.xs(2025, level="year").round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["fit", "score"])
    p.add_argument("db", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pollutants", nargs="+", choices=FIELDS, default=["PM2.5"])
    a = p.parse_args()
    for pol in a.pollutants:
        (fit if a.step == "fit" else score)(a.db, pol, a.out / pol)
