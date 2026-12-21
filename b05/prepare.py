"""Stream monthly maps to a small city panel. Never extract nested archives to disk."""

import argparse
import csv
import hashlib
import io
import sqlite3
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

FIELDS = ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3")
UNIT = "ug m-3"
LAT, LON = 90 - 0.75 * np.arange(241), 0.75 * np.arange(480)


def cell(lat, lon):
    if not (-90 <= lat <= 90 and -180 <= lon <= 360):
        raise ValueError("Invalid coordinates")
    return int(np.rint((90 - lat) / 0.75)), int(np.rint((lon % 360) / 0.75)) % 480


def footprint(source, out):
    """Count video footprints assigned to each native cell, using geometry only."""
    counts, skipped = Counter(), []
    seen = set()
    with zipfile.ZipFile(source) as bundle:
        for line in sorted(bundle.read("checksums.sha256").decode().splitlines()):
            digest, name = line.split()
            blob = bundle.read(name)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(name)
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    if member.name.endswith(".part"):
                        skipped.append(member.name)
                        continue
                    if member.name in seen or not member.name.endswith(".npz"):
                        raise ValueError(member.name)
                    seen.add(member.name)
                    city = member.name.split("/")[-2]
                    with np.load(
                        io.BytesIO(archive.extractfile(member).read()),
                        allow_pickle=False,
                    ) as a:
                        lat, lon = (
                            float(a["source_grid_lat"]),
                            float(a["source_grid_lon"]),
                        )
                        i, j = cell(lat, lon)
                        if not (
                            np.isclose(lat, LAT[i]) and np.isclose(lon % 360, LON[j])
                        ):
                            raise ValueError("Unexpected source grid")
                        counts[city, i, j] += 1
            print(name, len(seen), flush=True)
    with out.open("x") as f:
        w = csv.writer(f)
        w.writerow(("city", "lat", "lon", "weight"))
        for (city, i, j), n in sorted(counts.items()):
            w.writerow((city, LAT[i], LON[j], n))
    print(len(counts), "city-cell pairs, skipped", len(skipped))


def weights(path, dominant=False):
    groups = {}
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            city = row["city"].strip()
            ij = cell(float(row["lat"]), float(row["lon"]))
            w = float(row.get("weight", 1))
            if not city or not np.isfinite(w) or w <= 0:
                raise ValueError("Missing ID or invalid weight")
            groups.setdefault(city, Counter())[ij] += w
    cities = sorted(groups)
    rows, cols, vals = [], [], []
    for r, name in enumerate(cities):
        g = groups[name]
        if dominant:
            g = {min(g, key=lambda k: (-g[k], k)): 1}
        for (i, j), v in sorted(g.items()):
            rows.append(r)
            cols.append(i * 480 + j)
            vals.append(v / sum(g.values()))
    if not cities:
        raise ValueError("Empty roster")
    return cities, csr_matrix((vals, (rows, cols)), shape=(len(cities), 241 * 480))


def extract(source, roster, output, dominant=False):
    cities, w = weights(roster, dominant)
    if output.exists():
        raise FileExistsError(output)
    db = sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE monthly(city TEXT, month TEXT, pollutant TEXT, value REAL NOT NULL,
        PRIMARY KEY(pollutant, city, month)) WITHOUT ROWID;
    CREATE TABLE inputs(filename TEXT PRIMARY KEY, sha256 TEXT);
    CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    meta = {
        "unit": UNIT,
        "spatial": "dominant" if dominant else "weighted",
        "roster_sha256": hashlib.sha256(roster.read_bytes()).hexdigest(),
        "cities": len(cities),
        "cells": len(set(w.indices)),
        "pairs": w.nnz,
    }
    db.executemany("INSERT INTO meta VALUES(?,?)", meta.items())
    bundle = None if source.is_dir() else zipfile.ZipFile(source)
    try:
        for year in range(2011, 2026):
            for h in [1, 2]:
                name = f"pollution_{year}_H{h}.npz"
                if bundle and bundle.namelist().count(name) != 1:
                    raise ValueError(f"Missing or duplicate {name}")
                b = bundle.read(name) if bundle else (source / name).read_bytes()
                db.execute(
                    "INSERT INTO inputs VALUES(?,?)",
                    (name, hashlib.sha256(b).hexdigest()),
                )
                with np.load(io.BytesIO(b), allow_pickle=False) as a:
                    months = np.arange(1, 7) + 6 * (h - 1)
                    if not (
                        int(a["year"]) == year
                        and str(a["half"]) == f"H{h}"
                        and np.array_equal(a["months"], months)
                        and np.array_equal(a["latitude"], LAT)
                        and np.array_equal(a["longitude"], LON)
                        and str(a["source"]) == "CAMS EAC4 monthly mean"
                    ):
                        raise ValueError(f"Unexpected grid, source or dates in {name}")
                    variables = list(a["variables"].astype(str))
                    units = list(a["units"].astype(str))
                    data, valid = a["data"], a["valid_mask"]
                    if (
                        data.shape != (6, 241, 480, len(variables))
                        or valid.shape != data.shape
                    ):
                        raise ValueError(f"Unexpected dimensions in {name}")
                    for pol in FIELDS:
                        k = variables.index(pol)
                        if units[k] != UNIT or variables.count(pol) != 1:
                            raise ValueError(f"Check units/fields in {name}")
                        x = data[..., k].reshape(6, -1)
                        mask = valid[..., k].reshape(6, -1)
                        if not (
                            mask[:, w.indices].all()
                            and np.isfinite(x[:, w.indices]).all()
                        ):
                            raise ValueError(f"Invalid city input in {name} for {pol}")
                        values = w @ x.T
                        db.executemany(
                            "INSERT INTO monthly VALUES(?,?,?,?)",
                            (
                                (city, f"{year}-{m:02}", pol, float(v))
                                for city, seq in zip(cities, values)
                                for m, v in zip(months, seq)
                            ),
                        )
    finally:
        if bundle:
            bundle.close()
    db.commit()
    print(meta, db.execute("SELECT count(*) FROM monthly").fetchone())
    with sqlite3.connect(output) as dest:
        db.backup(dest)
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["footprint", "extract"])
    p.add_argument("source", type=Path)
    p.add_argument("roster", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dominant", action="store_true")
    args = p.parse_args()
    if args.operation == "footprint":
        footprint(args.source, args.roster)
    elif args.output:
        extract(args.source, args.roster, args.output, args.dominant)
    else:
        p.error("specify --output")
