"""Independent annual aggregation, model replay and geographical sensitivity."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .models import (
    FIXED,
    LEARNED,
    DLinear,
    NHiTS,
    PatchTST,
    features,
    normalize,
    seasonal,
)
from .run import fingerprints, metrics, read


def replay(h, modeldir, run):
    key, name = run["key"], run["model"]
    if name in FIXED[:3]:
        n = {"Climatology": 10, "Recent3": 3, "LastYear": 1}[name]
        return np.column_stack([h[:, j % 12 :: 12][:, -n:].mean(1) for j in range(60)])
    if name == "DampedHW":
        a = np.load(modeldir / "hw_terminal_state.npy")
        scale, level, trend, phi = a[:, :4].T
        return scale[:, None] * (
            level[:, None]
            + trend[:, None] * np.cumsum(phi[:, None] ** np.arange(1, 61), axis=1)
            + np.tile(a[:, 4:16], 5)
        )
    x = h[:, -48:]
    if name == "LightGBM":
        import lightgbm as lgb

        tree = lgb.Booster(model_file=str(modeldir / f"{key}.txt"))
        return tree.predict(features(x), num_threads=2).reshape(-1, 60) + seasonal(x, 3)
    net = {"DLinear": DLinear, "NHiTS": NHiTS, "PatchTST": PatchTST}[name]()
    net.load_state_dict(
        torch.load(modeldir / f"{key}.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    z, mu, sd = normalize(x)
    with torch.no_grad():
        return net(torch.tensor(z, dtype=torch.float32)).numpy() * sd + mu


def audit(db, folder):
    pol = folder.name
    hist, meta = read(db, pol, 2011, 2020)
    record = json.loads((folder / "run.json").read_text())
    if meta != record["metadata"] or fingerprints(hist) != record["history_sha256"]:
        raise ValueError("wrong database")
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as c:
        rows = pd.read_sql_query(
            """SELECT city,substr(month,1,4) AS year,
               AVG(value) AS y,COUNT(*) AS n FROM monthly WHERE pollutant=?
               AND month>='2021-01' GROUP BY city,year ORDER BY city,year""",
            c,
            params=[pol],
        )
    if not (rows.n == 12).all():
        raise ValueError("incomplete year")
    obs = (
        rows.pivot(index="city", columns="year", values="y").loc[hist.index].to_numpy()
    )
    scores = pd.read_csv(folder / "seed_scores.csv")
    saved = pd.read_csv(folder / "scores.csv")
    annual = pd.read_csv(folder / "annual.csv.gz")
    np.testing.assert_allclose(annual.Reference, obs.ravel(), rtol=1e-7)
    errors = {name: [] for name in FIXED + LEARNED}
    with np.load(folder / "forecasts.npz", allow_pickle=False) as p:
        np.testing.assert_array_equal(p["cities"], hist.index)
        for run in record["runs"]:
            key, name = run["key"], run["model"]
            pred = np.maximum(replay(hist.values.copy(), folder / "models", run), 0)
            np.testing.assert_allclose(pred, p[key], rtol=1e-6, atol=1e-6)
            yearly = np.stack([v.mean(1) for v in np.hsplit(p[key], 5)], axis=1)
            np.testing.assert_allclose(annual[key], yearly.ravel(), rtol=1e-7)
            diff = yearly - obs
            mask = scores.method == name
            mask &= scores.seed == run["seed"] if run["seed"] else scores.seed.isna()
            expected = scores[mask].sort_values("year")
            np.testing.assert_allclose(abs(diff).mean(0), expected.mae, atol=1e-9)
            np.testing.assert_allclose(
                np.linalg.norm(diff, axis=0) / np.sqrt(len(diff)),
                expected.rmse,
                atol=1e-9,
            )
            errors[name].append(np.abs(diff[:, -1]))
    for measure in ["mae", "rmse", "bias"]:
        np.testing.assert_allclose(
            scores.groupby(["method", "year"])[measure].mean(),
            saved.set_index(["method", "year"]).sort_index()[measure],
            rtol=1e-7,
            atol=1e-8,
        )
    return pd.DataFrame(
        {k: np.mean(v, axis=0) for k, v in errors.items()}, index=hist.index
    )


def country_sensitivity(error):
    """Descriptive paired resampling, with all cities of each country code together."""
    codes = error.index.str.rsplit("_", n=1).str[-1]
    groups = error.groupby(codes)
    agg = groups.sum().to_numpy()
    ct = groups.size().to_numpy()
    rng = np.random.default_rng(2020)
    samples = rng.multinomial(len(ct), np.full(len(ct), 1 / len(ct)), size=5000)
    mae = (samples @ agg) / (samples @ ct[:, None])
    diffs = mae - mae[:, [error.columns.get_loc("Recent3")]]
    return pd.DataFrame(
        {
            "city_mae": error.mean(),
            "country_equal_mae": groups.mean().mean(),
            "delta_vs_recent3": error.mean() - error.Recent3.mean(),
            "delta_p025": np.quantile(diffs, 0.025, axis=0),
            "delta_p975": np.quantile(diffs, 0.975, axis=0),
            "cities_beating_recent3": (error.sub(error.Recent3, axis=0) < -1e-9).sum(),
        }
    )


def historical_check(db, directory):
    """Earlier reference-only comparison with a shorter, five-year input."""
    x, _ = read(db, "PM2.5", 2011, 2015)
    y, _ = read(db, "PM2.5", 2016, 2020)
    np.testing.assert_array_equal(x.index, y.index)
    rows = []
    for n in (1, 3, 5):
        mae, rmse, _ = metrics(y.values, seasonal(x.values, n))
        for i in range(5):
            rows.append([n, i + 2016, mae[i], rmse[i]])
    pd.DataFrame(rows, columns=["years_used", "target_year", "mae", "rmse"]).to_csv(
        directory / "earlier_references.csv", index=False
    )


def run(data, results):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tables = []
    for f in sorted(results.glob("*/*/run.json")):
        folder = f.parent
        spatial = folder.parent.name
        err = audit(data / f"{spatial}.sqlite", folder)
        print(spatial, folder.name, "replay and aggregation verified", flush=True)
        scores = pd.read_csv(folder / "scores.csv")
        table = scores[scores.year.isin([2021, 2023, 2025])].pivot(
            index="method", columns="year", values=["mae", "rmse"]
        )
        table.columns = [f"{y}_{m}" for m, y in table.columns]
        table = table.reindex(list(FIXED + LEARNED)).reset_index()
        runs = json.loads(f.read_text())["runs"]
        counts = {r["model"]: r.get("trainable") for r in runs}
        table["neural_trainable"] = table.method.map(counts).astype("Int64")
        table["neural_trainable_pct"] = table.neural_trainable.where(
            table.neural_trainable.isna(), 100
        )
        table["unit"] = "ug m-3"
        table["cities"] = len(err)
        table.insert(0, "pollutant", folder.name)
        table.insert(0, "spatial", spatial)
        tables.append(table)
        if folder.name == "PM2.5":
            historical_check(data / f"{spatial}.sqlite", folder)
            country_sensitivity(err).to_csv(
                folder / "geography.csv", float_format="%.8g", index_label="method"
            )
    merged = pd.concat(tables, ignore_index=True)
    merged[
        [
            "spatial",
            "pollutant",
            "unit",
            "cities",
            "method",
            "neural_trainable",
            "neural_trainable_pct",
        ]
        + [f"{y}_{m}" for y in (2021, 2023, 2025) for m in ("mae", "rmse")]
    ].to_csv(results / "table_b05.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    run(a.data, a.results)
