"""Bilinear GFS -> WRF interpolation and 2D smoothing helpers shared by api/ and model/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[2]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS  # noqa: E402


def smooth_2d(arr: np.ndarray, k: int = 9) -> np.ndarray:
    p = k // 2
    padded = np.pad(arr, p, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += padded[di : di + arr.shape[0], dj : dj + arr.shape[1]]
    return out / float(k * k)


def bilinear_gfs_to_wrf(
    Xt: np.ndarray, wrf_lats_su: np.ndarray, wrf_lons: np.ndarray
) -> np.ndarray:
    """Bilinear interpolation: (N, 17, 13, 4) [row 0=north] -> (N, 70, 35, 4) [row 0=south]."""
    lat_g = GFS_LATS[::-1]  # south -> north
    Xs = Xt[:, ::-1]
    fi = np.interp(wrf_lats_su, lat_g, np.arange(len(lat_g)))
    fj = np.interp(wrf_lons, GFS_LONS, np.arange(len(GFS_LONS)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(GFS_LONS) - 2)
    di = (fi - i0)[None, :, None, None]
    dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]
    B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]
    D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(
        np.float32
    )
