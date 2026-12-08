"""Shared lab utilities: data, chronological cuts, official metric, features, registry.

Heavy outputs (predictions) go to LAB/runs/<model_id>/ and are never committed.
Committed per model: modelos_totales/<model_id>/{config.json, metrics.json}.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

LAB = Path(os.environ.get("PUCP_LAB", "D:/NOTAS/PUCP-lab"))
DATA = LAB / "data"
RUNS = LAB / "runs"
REPO = Path(__file__).resolve().parents[2]
TOTALES = REPO / "modelos_totales"
APROBADOS = REPO / "modelos_aprobados"

VARS = ("RH", "T", "U", "V")
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)
# (cal_start, eval_start, eval_end): train < cal_start, early stop on [cal, eval), score on [eval, end) hours%3==0
CUTS = {
    "O1": ("2024050900", "2024051600", "2024060100"),
    "O2": ("2024052500", "2024060100", "2024061600"),
    "O3": ("2024060900", "2024061600", "2024070100"),
}


def skill(pred: np.ndarray, true: np.ndarray) -> tuple[float, list[float]]:
    """Official metric: 1 - mean_v RMSE_v / DEN_v, RMSE over all pixels and times (float64)."""
    p = pred.reshape(-1, 4).astype(np.float64)
    t = true.reshape(-1, 4).astype(np.float64)
    rmse = np.sqrt(((p - t) ** 2).mean(0))
    return float(1 - (rmse / DEN).mean()), rmse.tolist()


class Data:
    """Hourly GFS (raw + interpolated to WRF grid) on one dense timeline, plus WRF targets."""

    def __init__(self) -> None:
        tr = np.load(DATA / "train.npz")
        te = np.load(DATA / "test.npz")
        st = np.load(DATA / "static.npz")
        self.static = {k: st[k] for k in st.files}
        self.t_train = tr["times"].astype(str)
        self.t_test = te["times"].astype(str)
        self.Y = tr["Y"].astype(np.float32)  # (Ntr,70,35,4)
        Gtr = np.load(LAB / "gfs_interp_train.npy").astype(np.float32)
        Gte = np.load(LAB / "gfs_interp_test.npy").astype(np.float32)
        Xtr = tr["X"].astype(np.float32)
        Xte = te["X"].astype(np.float32)
        # dense hourly timeline from first train hour to last test hour
        t0 = dt.datetime.strptime(self.t_train[0], "%Y%m%d%H")
        t1 = dt.datetime.strptime(self.t_test[-1], "%Y%m%d%H")
        n = int((t1 - t0).total_seconds() // 3600) + 1
        self.timeline = np.array([(t0 + dt.timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n)])
        self.pos = {s: i for i, s in enumerate(self.timeline)}
        self.G = np.zeros((n, 70, 35, 4), np.float32)
        self.X = np.zeros((n, 17, 13, 4), np.float32)
        have = np.zeros(n, bool)
        for times, G, X in ((self.t_train, Gtr, Xtr), (self.t_test, Gte, Xte)):
            idx = np.array([self.pos[s] for s in times])
            self.G[idx] = G
            self.X[idx] = X
            have[idx] = True
        # fill gaps with nearest available hour (only inputs; targets never filled)
        avail = np.flatnonzero(have)
        for i in np.flatnonzero(~have):
            j = avail[np.argmin(np.abs(avail - i))]
            self.G[i] = self.G[j]
            self.X[i] = self.X[j]
        self.have = have
        self.tr_idx = np.array([self.pos[s] for s in self.t_train])  # timeline index of each train sample
        # test target times = hours %3 == 0
        self.t_target = np.array([s for s in self.t_test if int(s[8:10]) % 3 == 0])
        self.tg_idx = np.array([self.pos[s] for s in self.t_target])
        self.hour = np.array([int(s[8:10]) for s in self.timeline])

    def split(self, cut: str):
        """Indices into the train arrays for train / cal / eval of a cut."""
        cal_s, ev_s, ev_e = CUTS[cut]
        t = self.t_train
        h = np.array([int(s[8:10]) for s in t])
        tr = np.flatnonzero(t < cal_s)
        cal = np.flatnonzero((t >= cal_s) & (t < ev_s) & (h % 3 == 0))
        ev = np.flatnonzero((t >= ev_s) & (t < ev_e) & (h % 3 == 0))
        return tr, cal, ev


def static_features(st: dict) -> np.ndarray:
    """(70,35,C) normalized terrain features."""
    dem = st["dem"].astype(np.float64)
    lat = st["wrf_lats"].astype(np.float64)
    lon = st["wrf_lons"].astype(np.float64)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    gy, gx = np.gradient(dem)
    slope = np.hypot(gx, gy)
    asp = np.arctan2(gy, gx)

    def smooth(a, k):
        from scipy.ndimage import uniform_filter
        return uniform_filter(a, size=k, mode="nearest")

    feats = [dem, slope, np.sin(asp) * slope, np.cos(asp) * slope, LA, LO,
             dem - smooth(dem, 5), dem - smooth(dem, 11)]
    out = np.stack([(f - f.mean()) / (f.std() + 1e-6) for f in feats], -1)
    return out.astype(np.float32)


def to_rows(pred: np.ndarray) -> np.ndarray:
    """(264,70,35,4) in test-target order -> (646800,4) in sample_submission order (time,row,col)."""
    assert pred.shape == (264, 70, 35, 4)
    return pred.reshape(-1, 4)


def save_run(model_id: str, family: str, config: dict, metrics: dict,
             oof: dict[str, np.ndarray] | None = None, test: np.ndarray | None = None) -> None:
    run = RUNS / model_id
    run.mkdir(parents=True, exist_ok=True)
    if oof:
        for cut, arr in oof.items():
            np.save(run / f"oof_{cut}.npy", arr.astype(np.float32))
    if test is not None:
        np.save(run / "test.npy", test.astype(np.float32))
    d = TOTALES / model_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_id": model_id, "family": family, **config}, indent=1))
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1))
    reg = TOTALES / "registry.csv"
    new = not reg.exists()
    with reg.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model_id", "family", "utc", "O1", "O2", "O3", "rmse_O3_RH", "rmse_O3_T", "rmse_O3_U",
                        "rmse_O3_V", "has_test", "notes"])
        o3 = metrics.get("O3", {}).get("rmse", [None] * 4)
        w.writerow([model_id, family, dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    metrics.get("O1", {}).get("skill"), metrics.get("O2", {}).get("skill"),
                    metrics.get("O3", {}).get("skill"), *[None if x is None else round(x, 5) for x in o3],
                    test is not None, config.get("notes", "")])
