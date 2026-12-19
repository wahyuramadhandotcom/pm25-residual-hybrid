"""LSTM and CNN-LSTM (architectures of Badouch and Belhoucine, 2026) in PyTorch, CPU.

Input of a row (site, origin t): the hourly window [t - W + 1, t] of the site's own PM2.5,
its covariates and wind (forward-filled for at most the configured hours, then the
training median plus a missingness channel for PM2.5), standardised with training-block
statistics. The window never reaches past t, and other sites are not used (D13). A static
vector (site one-hot, target-hour and target-day-of-year terms, heating flag in Beijing)
is joined to the last recurrent state, so one pooled model serves all sites and the target
calendar of the horizon (D24). Target standardised with training statistics.

Protocol: early stopping on validation MSE (patience, max epochs); then one refit on
training + validation for the selected number of epochs; test predicted once.
Schedule (D49): `schedule: epoch` (published, default) checks after every epoch;
`schedule: site_epoch` checks every ceil(n_fit / (n_sites x batch)) batches, with patience and
maximum counted in checks. The published path is unchanged. Seeds are
set for Python, NumPy and PyTorch, and deterministic algorithms are enforced.
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd

from . import Result, Timer


def _set_seed(seed: int, threads: int | None) -> None:
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if threads:
        torch.set_num_threads(threads)


def sequence_inputs(design, panel: pd.DataFrame, mcfg: dict, window: int):
    """Per-site hourly channel matrices and, for every design row, the window end index."""
    from ..design import _wind
    f = mcfg["features"]
    name = design.name
    covs = list(f["covariates"][name])
    lim = f["forward_fill_limit_hours"]
    p = panel.sort_values(["city", "site", "ts"], kind="mergesort").reset_index(drop=True)
    g = p.groupby(["city", "site"], sort=False)
    ch = pd.DataFrame({"pm25": g["pm25"].ffill(limit=lim)})
    for c in covs:
        ch[c] = g[c].ffill(limit=lim)
    w = _wind(g[f["wind"][name]].ffill(limit=lim), f["wind"][name])
    ch = pd.concat([ch, w], axis=1)
    phys = f.get("physical") or {}
    if phys.get("enabled"):
        # Stage 2b set F1 (D33, D34) as extra hourly channels; every value at hour tau uses
        # data at or before tau, so the window [t - W + 1, t] stays inside the past.
        from ..physical import physical_frame
        x = physical_frame(p, name, lim, rain_windows=tuple(phys.get("rain_windows", (6, 24))),
                           pres_lag=int(phys.get("pres_lag", 24)))
        ch = pd.concat([ch, x.set_axis(ch.index)], axis=1)
    if (f.get("upwind") or {}).get("enabled"):
        raise NotImplementedError("upwind channel not implemented (not accepted, D34)")
    ch["pm25_isna"] = ch["pm25"].isna().astype(float)
    train_end = design.bounds["train"][1]
    is_tr = (p["ts"] <= train_end).to_numpy()
    cols = list(ch.columns)
    arr = ch.to_numpy(float)
    med = np.nanmedian(arr[is_tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    nan = np.isnan(arr)
    arr[nan] = np.take(med, np.nonzero(nan)[1])
    mu, sd = arr[is_tr].mean(axis=0), arr[is_tr].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    arr = ((arr - mu) / sd).astype(np.float32)
    # global position of (site, origin) in `arr`
    start = {}
    ts0 = {}
    for (c, s), idx in g.indices.items():
        start[(c, s)] = int(idx[0])
        ts0[(c, s)] = p.loc[idx[0], "ts"]
    fr = design.frame
    pos = np.array([start[(c, s)] + int((o - ts0[(c, s)]) / pd.Timedelta("1h"))
                    for c, s, o in zip(fr["city"], fr["site"], fr["origin"])], dtype=np.int64)
    first = np.array([start[(c, s)] for c, s in zip(fr["city"], fr["site"])], dtype=np.int64)
    # Windows that would start before a site's first hour (only the first hours of the
    # training block) repeat the first hour instead (left padding).
    static_cols = [c for c in fr.columns if c.startswith("site_d") or c in
                   ("target_hour_sin", "target_hour_cos", "target_doy_sin", "target_doy_cos", "target_heating")]
    static = fr[static_cols].to_numpy(np.float32)
    return arr, pos, first, static, cols


def _make_net(kind: str, n_ch: int, n_static: int, cfg: dict):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "cnn_lstm":
                layers, c_in = [], n_ch
                for _ in range(cfg["conv_layers"]):
                    layers += [nn.Conv1d(c_in, cfg["conv_filters"], cfg["kernel"], padding=cfg["kernel"] // 2), nn.ReLU()]
                    c_in = cfg["conv_filters"]
                self.conv = nn.Sequential(*layers)
                rnn_in = c_in
            else:
                self.conv = None
                rnn_in = n_ch
            self.rnn = nn.LSTM(rnn_in, cfg["hidden"], cfg["layers"], batch_first=True,
                               dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.0)
            self.head = nn.Linear(cfg["hidden"] + n_static, 1)

        def forward(self, x, s):
            if self.conv is not None:
                x = self.conv(x.transpose(1, 2)).transpose(1, 2)
            out, _ = self.rnn(x)
            return self.head(torch.cat([out[:, -1, :], s], dim=1)).squeeze(1)

    return Net()


def _batches(n, bs, rng=None):
    idx = np.arange(n) if rng is None else rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _gather(arr, pos, first, window):
    offs = np.arange(-window + 1, 1)
    return arr[np.maximum(pos[:, None] + offs[None, :], first[:, None])]


def _fit(kind, cfg, arr, pos, first, static, y, mask_fit, mask_val, window, epochs_fixed, seed, threads):
    import torch
    _set_seed(seed, threads)
    net = _make_net(kind, arr.shape[1], static.shape[1], cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    lossf = torch.nn.MSELoss()
    rng = np.random.default_rng(seed)
    fit_idx = np.nonzero(mask_fit)[0]
    val_idx = np.nonzero(mask_val)[0] if mask_val is not None else None
    best, best_ep, best_state, wait, hist = np.inf, 0, None, 0, []
    n_ep = epochs_fixed or cfg["max_epochs"]
    for ep in range(1, n_ep + 1):
        net.train()
        for b in _batches(len(fit_idx), cfg["batch_size"], rng):
            ii = fit_idx[b]
            xb = torch.from_numpy(_gather(arr, pos[ii], first[ii], window))
            sb = torch.from_numpy(static[ii])
            yb = torch.from_numpy(y[ii])
            opt.zero_grad()
            loss = lossf(net(xb, sb), yb)
            loss.backward()
            opt.step()
        if val_idx is None:
            continue
        pv = _predict(net, arr, pos[val_idx], first[val_idx], static[val_idx], window)
        mse = float(np.mean((pv - y[val_idx]) ** 2))
        hist.append(mse)
        if mse < best:
            best, best_ep, wait = mse, ep, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_ep, hist


def checks_per_site_epoch(n_rows: int, n_sites: int, batch_size: int) -> int:
    """Batches per validation check under the site-epoch schedule (D49)."""
    return max(1, int(np.ceil(n_rows / (n_sites * batch_size))))


def _fit_site_epochs(kind, cfg, arr, pos, first, static, y, mask_fit, mask_val, window,
                     checks_fixed, seed, threads, n_sites):
    """Candidate schedule S of D49: a validation check every k batches, k = one pass over one
    site's worth of rows; patience and maximum counted in checks. Everything else as `_fit`."""
    import torch
    _set_seed(seed, threads)
    net = _make_net(kind, arr.shape[1], static.shape[1], cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    lossf = torch.nn.MSELoss()
    rng = np.random.default_rng(seed)
    fit_idx = np.nonzero(mask_fit)[0]
    val_idx = np.nonzero(mask_val)[0] if mask_val is not None else None
    bs = cfg["batch_size"]
    k = checks_per_site_epoch(len(fit_idx), n_sites, bs)

    def stream():
        while True:                                  # reshuffle at every pass over the rows
            for b in _batches(len(fit_idx), bs, rng):
                yield fit_idx[b]

    batches = stream()
    best, best_c, best_state, wait, hist = np.inf, 0, None, 0, []
    n_checks = checks_fixed or cfg["max_epochs"]
    for c in range(1, n_checks + 1):
        net.train()
        for _ in range(k):
            ii = next(batches)
            xb = torch.from_numpy(_gather(arr, pos[ii], first[ii], window))
            sb = torch.from_numpy(static[ii])
            yb = torch.from_numpy(y[ii])
            opt.zero_grad()
            loss = lossf(net(xb, sb), yb)
            loss.backward()
            opt.step()
        if val_idx is None:
            continue
        pv = _predict(net, arr, pos[val_idx], first[val_idx], static[val_idx], window)
        mse = float(np.mean((pv - y[val_idx]) ** 2))
        hist.append(mse)
        if mse < best:
            best, best_c, wait = mse, c, 0
            best_state = {kk: v.detach().clone() for kk, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_c, hist, k


def _predict(net, arr, pos, first, static, window, bs=4096):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pos), bs):
            out.append(net(torch.from_numpy(_gather(arr, pos[i:i + bs], first[i:i + bs], window)),
                           torch.from_numpy(static[i:i + bs])).numpy())
    return np.concatenate(out) if out else np.empty(0)


def run_neural(design, panel, mcfg, kind: str, seeds=None, threads: int | None = None) -> Result:
    cfg = dict(mcfg["models"][kind])
    window = int(mcfg["models"]["lstm"]["window"])
    for k in ("hidden", "layers", "dropout", "learning_rate", "batch_size", "max_epochs", "patience"):
        cfg.setdefault(k, mcfg["models"]["lstm"][k])
    seeds = list(seeds or mcfg["seeds"]["neural"])
    with Timer() as t:
        arr, pos, first, static, cols = sequence_inputs(design, panel, mcfg, window)
        fr = design.frame
        blk = fr["block"].to_numpy()
        y_raw = fr["y"].to_numpy(float)
        tr = blk == "train"
        mu, sd = y_raw[tr].mean(), y_raw[tr].std()
        y = ((y_raw - mu) / sd).astype(np.float32)
        va, te, tv = blk == "validation", blk == "test", blk != "test"
        per_seed = {}
        schedule = cfg.get("schedule", "epoch")              # D49: "epoch" (published) or "site_epoch"
        n_sites = int(fr["site_code"].nunique())
        for sd_ in seeds:
            if schedule == "epoch":
                net, ep, hist = _fit(kind, cfg, arr, pos, first, static, y, tr, va, window, None, sd_, threads)
                pv = _predict(net, arr, pos[va], first[va], static[va], window) * sd + mu
                net2, _, _ = _fit(kind, cfg, arr, pos, first, static, y, tv, None, window, max(ep, 1), sd_, threads)
                extra_s = {}
            elif schedule == "site_epoch":
                net, ep, hist, k = _fit_site_epochs(kind, cfg, arr, pos, first, static, y, tr, va, window,
                                                    None, sd_, threads, n_sites)
                pv = _predict(net, arr, pos[va], first[va], static[va], window) * sd + mu
                net2, _, _, k2 = _fit_site_epochs(kind, cfg, arr, pos, first, static, y, tv, None, window,
                                                  max(ep, 1), sd_, threads, n_sites)
                extra_s = {"batches_per_check": k, "batches_per_check_refit": k2}
            else:
                raise ValueError(f"unknown neural schedule {schedule!r}")
            pt = _predict(net2, arr, pos[te], first[te], static[te], window) * sd + mu
            per_seed[sd_] = {"val": np.maximum(pv, 0.0), "test": np.maximum(pt, 0.0),
                             "best_epoch": ep, "val_curve": hist, "schedule": schedule, **extra_s}
    s0 = seeds[0]
    return Result(kind, per_seed[s0]["val"], per_seed[s0]["test"],
                  params={k: cfg[k] for k in cfg if k != "source"}, runtime_s=t.s,
                  extra={"per_seed": per_seed, "channels": cols}).check(design)
