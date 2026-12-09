"""CPU probe: which ingredients matter? Low-rank (EOF-free) dual ridge from the whole GFS field + local features.
Evaluated on development folds only. Appends to experiments/registry.csv."""
import csv, time
import numpy as np
import pandas as pd
from common import *

tr, st = load("train"), static()
X, Y, t = tr["X"], tr["Y"], tr["times"]
I = interp_to_wrf(X, st); h = hours(t); n = len(t)
d = pd.to_datetime(t, format="%Y%m%d%H"); pos = {k: i for i, k in enumerate(d)}
lag = lambda k: np.array([pos.get(x + pd.Timedelta(hours=k), i) for i, x in enumerate(d)])
a = 2 * np.pi * h / 24
HH = np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1)


def global_features(trm, lags):
    mu = X[trm].mean(0); sd = X[trm].std((0, 1, 2))
    Z = (X - mu) / sd
    return np.concatenate([Z[lag(k)].reshape(n, -1) for k in lags] + [HH * 10], 1).astype(np.float64)


def run(fold, lags, lam, base, halflife=None):
    """Dual ridge: pred = base + K (K + lam I)^-1 resid. base = 'clim' or 'gfs'."""
    trm, vam = split(t, fold)
    F = global_features(trm, lags); F /= np.sqrt(F.shape[1])
    if base == "clim":
        B = np.stack([Y[trm & (h == k)].mean(0) for k in range(24)])[h]
    else:
        B = I
    R = (Y[trm] - B[trm]).reshape(trm.sum(), -1).astype(np.float64)
    wt = np.ones(trm.sum())
    if halflife:
        age = (d[trm].max() - d[trm]).total_seconds().values / 86400
        wt = 0.5 ** (age / halflife)
    wt /= wt.mean(); sw = np.sqrt(wt)[:, None]
    mean = (wt[:, None] * R).sum(0) / wt.sum()
    Ft, Fv = F[trm], F[vam]
    K = Ft @ Ft.T; Kv = Fv @ Ft.T
    alpha = np.linalg.solve(sw * K * sw.T + lam * np.eye(len(K)), sw * (R - mean))
    P = ((Kv * sw.T) @ alpha + mean).reshape((-1,) + Y.shape[1:]).astype(np.float32) + B[vam]
    P[..., 0] = P[..., 0].clip(0, 100)
    return score(P, Y[vam], t[vam]), P


if __name__ == "__main__":
    reg = ROOT / "experiments" / "registry.csv"; reg.parent.mkdir(exist_ok=True)
    configs = [((0,), 0.1, "clim", None), ((0,), 0.1, "gfs", None), ((0,), 0.03, "gfs", None), ((0,), 0.3, "gfs", None),
               ((-3, 0, 3), 0.1, "gfs", None), ((-6, -3, -1, 0, 1, 3), 0.1, "gfs", None),
               ((-3, 0, 3), 0.1, "gfs", 30)]
    new = not reg.exists()
    with open(reg, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "model", "config", "fold", "score", "RH", "T", "U", "V", "seconds", "device"])
        for c, (lags, lam, base, hl) in enumerate(configs):
            out = []
            for fold in FOLDS:
                t0 = time.time(); (s, r), _ = run(fold, lags, lam, base, hl)
                w.writerow([f"gridge{c:02d}", "global_ridge", f"lags={lags} lam={lam} base={base} hl={hl}", fold[0],
                            round(s, 5), *r.values(), round(time.time() - t0, 1), "cpu"])
                out.append(s)
            print(c, lags, lam, base, hl, np.round(out, 4), "mean", round(float(np.mean(out)), 4), flush=True)
