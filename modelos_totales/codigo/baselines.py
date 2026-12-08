"""Cheap reference models to calibrate the local scale (CPU, seconds)."""
from __future__ import annotations

import numpy as np

import lab


def pixel_hour_bias(D: lab.Data, train_idx: np.ndarray, recent_days: int | None = None) -> np.ndarray:
    """Mean residual (Y - G) per hour-of-day (0..23) and pixel, from the given train samples."""
    t = D.t_train[train_idx]
    if recent_days:
        last = sorted(t)[-1]
        import datetime as dt
        cut = (dt.datetime.strptime(last, "%Y%m%d%H") - dt.timedelta(days=recent_days)).strftime("%Y%m%d%H")
        train_idx = train_idx[t >= cut]
    G = D.G[D.tr_idx[train_idx]]
    R = D.Y[train_idx] - G
    h = D.hour[D.tr_idx[train_idx]]
    out = np.zeros((24, 70, 35, 4), np.float32)
    for hh in range(24):
        k = h == hh
        out[hh] = R[k].mean(0) if k.any() else 0
    return out


def run(name: str, recent: int | None, use_bias: bool = True):
    D = lab.Data()
    metrics, oof = {}, {}
    for cut in ("O1", "O2", "O3"):
        tr, cal, ev = D.split(cut)
        G = D.G[D.tr_idx[ev]]
        pred = G.copy()
        if use_bias:
            b = pixel_hour_bias(D, np.concatenate([tr, cal]), recent)
            pred = G + b[D.hour[D.tr_idx[ev]]]
        s, r = lab.skill(pred, D.Y[ev])
        metrics[cut] = {"skill": round(s, 5), "rmse": [round(x, 5) for x in r]}
        oof[cut] = pred
    # test: fit on all train
    test = D.G[D.tg_idx].copy()
    if use_bias:
        b = pixel_hour_bias(D, np.arange(len(D.t_train)), recent)
        test = test + b[D.hour[D.tg_idx]]
    print(name, metrics)
    lab.save_run(name, "baseline", {"recent_days": recent, "use_bias": use_bias,
                                    "notes": "GFS bilinear + mean residual per pixel-hour"}, metrics, oof, test)


if __name__ == "__main__":
    run("B00_gfs_interp", None, use_bias=False)
    run("B01_gfs_pixelhour_bias", None)
    run("B02_gfs_pixelhour_bias_recent21d", 21)
