import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from b05.check import replay
from b05.compare import compare, export_history
from b05.models import forecast, seasonal, windows
from b05.prepare import cell, weights
from b05.run import metrics, read


class Protocol(unittest.TestCase):
    def test_window_endpoints(self):
        x, y = windows(np.arange(240).reshape(2, 120))
        self.assertEqual(x.shape, (26, 48))
        self.assertEqual(y.shape, (26, 60))
        self.assertEqual((y[0, 0], y[12, -1], x[13, 0], y[-1, -1]), (48, 119, 120, 239))

    def test_mean_before_errors(self):
        p = np.array([[1, -1] * 30, [2] * 60])
        mae, rmse, bias = metrics(np.zeros_like(p), p)
        np.testing.assert_allclose(mae, 1)
        np.testing.assert_allclose(rmse, np.sqrt(2))
        np.testing.assert_allclose(bias, 1)

    def test_malformed_data(self):
        for a in (np.zeros((2, 59)), np.full((2, 60), np.nan)):
            with self.assertRaises(ValueError):
                metrics(np.zeros((2, 60)), a)
        with self.assertRaises(ValueError):
            forecast("Recent3", np.zeros((2, 180)), None)

    def test_last_three_calendar_years(self):
        x = np.arange(120)[None, :]
        np.testing.assert_array_equal(
            seasonal(x, 3), np.tile(np.arange(96, 108), (1, 5))
        )

    def test_longitude_wrap_and_weights(self):
        self.assertEqual(cell(0, -0.75), cell(0, 359.25))
        self.assertEqual(cell(0, -0.01), cell(0, 0))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test.csv"
            f.write_text("city,lat,lon,weight\nA,90,0,1\nA,90,0.75,3\nB,90,0,1\n")
            cities, w = weights(f)
            self.assertEqual(cities, ["A", "B"])
            np.testing.assert_allclose(w[:, :2].toarray(), [[0.25, 0.75], [1, 0]])
            np.testing.assert_allclose(
                weights(f, True)[1][:, :2].toarray(), [[0, 1], [1, 0]]
            )

    def test_replay_damped_trend(self):
        with tempfile.TemporaryDirectory() as d:
            h = np.random.default_rng(7).uniform(3, 6, (4, 120))
            h[:, -1] += 20
            p, _ = forecast("DampedHW", h, Path(d))
            r = replay(h, Path(d), {"model": "DampedHW", "key": "DampedHW"})
            np.testing.assert_allclose(p, r.clip(min=0), atol=1e-8)

    def test_holdout_isolation_and_external_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "x.sqlite"
            with sqlite3.connect(db) as c:
                c.executescript("""CREATE TABLE monthly(city,month,pollutant,value);
                CREATE TABLE meta(key,value);
                INSERT INTO meta VALUES('cities','2'),('unit','ug m-3');""")
                c.executemany(
                    "INSERT INTO monthly VALUES(?,?,?,?)",
                    [
                        (city, str(m), "PM2.5", v)
                        for city, v in (("a", 3), ("b", 8))
                        for m in pd.period_range("2011-01", "2025-12", freq="M")
                    ],
                )
            out = Path(d) / "offer"
            export_history(db, "PM2.5", out)
            with sqlite3.connect(db) as c:
                c.execute("UPDATE monthly SET value=value+10 WHERE month>='2021-01'")
            x, _ = read(db, "PM2.5", 2011, 2020)
            self.assertEqual(x.shape, (2, 120))
            np.testing.assert_array_equal(
                x, pd.read_csv(out / "history.csv.gz", index_col=0)
            )
            path = out / "prediction_template.csv"
            pred = pd.read_csv(path, index_col=0)
            self.assertTrue(pred.isna().all().all())
            pred.loc["a"] = 13
            pred.loc["b"] = 18
            pred.iloc[::-1].to_csv(path)
            np.testing.assert_allclose(compare(db, "PM2.5", path).mae, 0)
            pred.iloc[1:].to_csv(path)
            with self.assertRaises(ValueError):
                compare(db, "PM2.5", path)
