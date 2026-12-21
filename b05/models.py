"""Direct forecasts from pre-cutoff city histories only."""

import numpy as np
import torch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from torch import nn
from torch.nn import functional as F

LOOK, H = 48, 60
SEEDS = (11, 29, 47)
FIXED = ("LastYear", "Climatology", "Recent3", "DampedHW")
LEARNED = ("LightGBM", "DLinear", "NHiTS", "PatchTST")


def windows(history):
    # The last possible training window ends at the forecast origin.
    w = np.lib.stride_tricks.sliding_window_view(history, LOOK + H, axis=1)
    w = w.reshape(-1, LOOK + H)
    return w[:, :LOOK].copy(), w[:, LOOK:].copy()


def seasonal(x, n):
    return np.tile(x[:, -12 * n :].reshape(len(x), n, 12).mean(1), (1, 5))


def holt(x, folder):
    output, params = [], []
    retries = 0
    for y in x:
        scale = max(y.mean(), 1e-6)
        model = ExponentialSmoothing(
            y / scale,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        )
        fit = model.fit(use_brute=False)
        if not fit.mle_retvals.success:
            retries += 1
            fit = model.fit(use_brute=True, method="SLSQP")
        if not fit.mle_retvals.success:
            raise ValueError("Holt-Winters did not converge")
        # Extrapolate the last 12 *updated* seasonal states explicitly.
        # statsmodels 0.14.4 forecast() can substitute the prior December.
        phi = fit.params["damping_trend"]
        months = np.arange(1, H + 1)
        drift = phi * (1 - phi**months) / (1 - phi) if phi != 1 else months
        output.append(
            scale
            * (
                fit.level[-1]
                + drift * fit.trend[-1]
                + np.tile(fit.season[-12:], H // 12)
            )
        )
        params.append(
            [
                scale,
                fit.level[-1],
                fit.trend[-1],
                fit.params["damping_trend"],
                *fit.season[-12:],
                fit.params["smoothing_level"],
                fit.params["smoothing_trend"],
                fit.params["smoothing_seasonal"],
            ]
        )
    np.save(folder / "hw_terminal_state.npy", params)
    return np.array(output), {"retries": retries, "coefficients_per_city": 18}


def features(x):
    # Index by time to predict and position in the seasonal cycle, relative to the cutoff.
    n = len(x)
    h = np.tile(np.arange(H), n)
    yr = x.reshape(n, 4, 12)
    annual = yr.mean(2)
    stats = np.column_stack(
        [annual, annual[:, -1] - annual[:, 0], x.std(1), x[:, -1], x[:, -3:].mean(1)]
    )
    phase = yr.transpose(0, 2, 1).reshape(n * 12, 4)
    idx = np.repeat(np.arange(n) * 12, H) + h % 12
    return np.column_stack(
        [
            np.repeat(stats, H, axis=0),
            phase[idx],
            phase[idx].mean(1),
            phase[idx, 3] - phase[idx, 0],
            h + 1,
            np.cos(h * np.pi / 6),
            np.sin(h * np.pi / 6),
        ]
    ).astype("f")


def tree(x, y, test, folder, seed):
    # Torch loads the OpenMP runtime needed by the macOS LightGBM wheel.
    import lightgbm as lgb

    # A single pooled booster predicts a correction to a recent seasonal reference.
    ds = lgb.Dataset(features(x), label=(y - seasonal(x, 3)).ravel())
    booster = lgb.train(
        {
            "objective": "regression_l1",
            "learning_rate": 0.06,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.9,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 3,
            "verbosity": -1,
        },
        ds,
        num_boost_round=120,
    )
    booster.save_model(str(folder / f"LightGBM_{seed}.txt"))
    pred = booster.predict(features(test), num_threads=3).reshape(-1, H) + seasonal(
        test, 3
    )
    return pred, {
        "trees": booster.num_trees(),
        "leaves": sum(t["num_leaves"] for t in booster.dump_model()["tree_info"]),
    }


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(LOOK, H)
        self.rest = nn.Linear(LOOK, H)
        for layer in [self.trend, self.rest]:
            nn.init.constant_(layer.weight, 1 / LOOK)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        low = F.avg_pool1d(F.pad(x[:, None], (6, 6), mode="replicate"), 13, 1).squeeze(
            1
        )
        return self.trend(low) + self.rest(x - low)


class NHiTS(nn.Module):
    def __init__(self):
        super().__init__()
        self.scales = (12, 3, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(LOOK // s, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, (LOOK if s != 1 else 0) + H // s),
                )
                for s in self.scales
            ]
        )

    def forward(self, x):
        result = 0
        for s, net in zip(self.scales, self.blocks):
            a = net(F.max_pool1d(x[:, None], s).squeeze(1))
            knots = a[:, -(H // s) :]
            result = (
                result
                + F.interpolate(
                    knots[:, None], size=H, mode="linear", align_corners=False
                )[:, 0]
            )
            if s != 1:
                x = x - a[:, :LOOK]
        return result


class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(12, 32)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 7, 32))
        self.encoder = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, dropout=0.1, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(7 * 32, H)

    def forward(self, x):
        tokens = self.embed(x.unfold(1, 12, 6)) + self.pos
        return self.head(self.encoder(tokens).flatten(1))


def normalize(x):
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True).clip(min=1e-5)
    return (x - mu) / sd, mu, sd


def neural(name, x, y, test, folder, seed):
    torch.manual_seed(seed)
    net = {"DLinear": DLinear, "NHiTS": NHiTS, "PatchTST": PatchTST}[name]()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003 if name != "PatchTST" else 0.001)
    z, mu, sd = normalize(x)
    xx, yy = [torch.tensor(a, dtype=torch.float32) for a in (z, (y - mu) / sd)]
    for _ in range(16):
        for ix in torch.randperm(len(xx)).split(256):
            out = net(xx[ix])
            err = out - yy[ix]
            # Retain monthly structure while giving annual levels explicit weight.
            annual = err.reshape(-1, 5, 12).mean(2)
            loss = err.abs().mean() + annual.abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    torch.save(net.state_dict(), folder / f"{name}_{seed}.pt")
    z, mu, sd = normalize(test)
    with torch.no_grad():
        pred = net(torch.tensor(z, dtype=torch.float32)).numpy() * sd + mu
    return pred, {
        "trainable": sum(p.numel() for p in net.parameters()),
        "trainable_pct": 100,
    }


def forecast(name, history, folder, seed=None):
    if history.ndim != 2 or history.shape[1] != 120 or not np.isfinite(history).all():
        raise ValueError("Need 120 complete historical months per city")
    if name in FIXED[:3]:
        pred, info = (
            seasonal(history, {"LastYear": 1, "Climatology": 10, "Recent3": 3}[name]),
            {},
        )
    elif name == "DampedHW":
        pred, info = holt(history, folder)
    else:
        x, y = windows(history)
        test = history[:, -LOOK:]
        if name == "LightGBM":
            pred, info = tree(x, y, test, folder, seed)
        else:
            pred, info = neural(name, x, y, test, folder, seed)
        info["train_windows"] = len(x)
    if pred.shape != (len(history), H) or not np.isfinite(pred).all():
        raise ValueError("Incomplete forecast")
    info["clipped"] = int((pred < 0).sum())
    return np.maximum(pred, 0), info
