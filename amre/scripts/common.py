"""Shared data loading, official metric, time splits and GFS->WRF interpolation."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VARS = ["RH", "T", "U", "V"]
SCALE = np.array([25.360, 2.0652, 2.6776, 2.0876])  # official metric denominators

# Chronological folds: (name, validation start, validation end). Train = everything before start.
# "holdout" is reserved: do not tune against it.
FOLDS = [("may_a", "2024050100", "2024051523"),
         ("may_b", "2024051600", "2024053123"),
         ("jun_a", "2024060100", "2024061523")]
HOLDOUT = ("holdout", "2024061600", "2024063023")


def find(name):
    for base in [ROOT / "data" / "raw", Path("/kaggle/input"), Path(".")]:
        hits = sorted(base.rglob(name)) if base.exists() else []
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def load(split):
    d = np.load(find(f"{split}.npz"), allow_pickle=False)
    return {k: (d[k].astype(str) if k == "times" else d[k]) for k in d.files}


def static():
    d = np.load(find("static.npz"), allow_pickle=False)
    return {k: d[k] for k in d.files}


def hours(times):
    return np.array([int(t[-2:]) for t in times])


def split(times, fold):
    _, a, b = fold
    return times < a, (times >= a) & (times <= b)


def rmse(pred, true):
    return np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2), dtype=np.float64))


def score(pred, true, times=None):
    """Official score. If times given, evaluate only every-3-hour steps (as Kaggle does)."""
    if times is not None:
        m = hours(times) % 3 == 0
        pred, true = pred[m], true[m]
    r = rmse(pred, true)
    return float(1 - (r / SCALE).mean()), {v: round(float(x), 4) for v, x in zip(VARS, r)}


def interp_to_wrf(X, st):
    """Bilinear interpolation of GFS (n,17,13,C; row 0 = north) to WRF grid (row 0 = south)."""
    glat, glon = st["gfs_lats"], st["gfs_lons"]
    fy = (st["wrf_lats"] - glat[0]) / (glat[1] - glat[0])
    fx = (st["wrf_lons"] - glon[0]) / (glon[1] - glon[0])
    y0 = np.clip(np.floor(fy).astype(int), 0, len(glat) - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(glon) - 2)
    wy = (fy - y0)[None, :, None, None].astype(np.float32)
    wx = (fx - x0)[None, None, :, None].astype(np.float32)
    a = X[:, y0][:, :, x0]; b = X[:, y0][:, :, x0 + 1]
    c = X[:, y0 + 1][:, :, x0]; d = X[:, y0 + 1][:, :, x0 + 1]
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy
