"""CPU probe 2: kernel ridge (linear / RBF) on the whole GFS field with temporal context. Dev folds only."""
import csv, time
import numpy as np
from common import *
from ridge import X, Y, t, h, d, lag, HH, n

CLIMS = {f[0]: np.stack([Y[(t < f[1]) & (h == k)].mean(0) for k in range(24)]) for f in FOLDS}


def feats(trm, lags, hw):
    Z = (X - X[trm].mean(0)) / X[trm].std((0, 1, 2))
    F = np.concatenate([Z[lag(k)].reshape(n, -1) for k in lags], 1).astype(np.float64)
    F /= np.sqrt(F.shape[1])
    return np.concatenate([F, HH * hw], 1)


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def run(fold, lags=(0,), kernel="lin", lam=0.3, gamma=1.0, hw=0.3, mix=0.5):
    trm, vam = split(t, fold)
    F = feats(trm, lags, hw); Ft, Fv = F[trm], F[vam]
    K = Ft @ Ft.T; Kv = Fv @ Ft.T
    if kernel != "lin":
        D, Dv = sqdist(Ft, Ft), sqdist(Fv, Ft)
        g = gamma / np.median(D)
        E, Ev = np.exp(-g * D), np.exp(-g * Dv)
        if kernel == "rbf":
            K, Kv = E, Ev
        else:  # lin+rbf
            s = np.mean(np.diag(K))
            K = (1 - mix) * K / s + mix * E; Kv = (1 - mix) * Kv / s + mix * Ev
    C = CLIMS[fold[0]][h]
    R = (Y[trm] - C[trm]).reshape(trm.sum(), -1).astype(np.float64)
    m = R.mean(0)
    al = np.linalg.solve(K + lam * np.eye(len(K)), R - m)
    P = (Kv @ al + m).reshape((-1,) + Y.shape[1:]).astype(np.float32) + C[vam]
    P[..., 0] = P[..., 0].clip(0, 100)
    return score(P, Y[vam], t[vam]), P


if __name__ == "__main__":
    L3, L6, L9 = (-3, 0, 3), (-6, -3, 0, 3), (-12, -6, -3, -1, 0, 1, 3, 6)
    grid = []
    for lam in (0.1, 0.3, 1.0):
        grid += [dict(lags=L, lam=lam) for L in ((0,), L3, L6, L9)]
    for lam in (0.003, 0.01, 0.03, 0.1):
        grid += [dict(lags=L, kernel="rbf", lam=lam, gamma=g) for L in ((0,), L6, L9) for g in (0.2, 0.5, 1.0)]
    for lam in (0.03, 0.1, 0.3):
        grid += [dict(lags=L, kernel="both", lam=lam, gamma=g) for L in (L6, L9) for g in (0.3, 1.0)]
    res = []
    for cfg in grid:
        t0 = time.time()
        s = [run(f, **cfg)[0] for f in FOLDS]
        res.append((float(np.mean([x[0] for x in s])), cfg, s, time.time() - t0))
    res.sort(key=lambda r: -r[0])
    with open(ROOT / "experiments" / "registry.csv", "a", newline="") as f:
        w = csv.writer(f)
        for rank, (m, cfg, s, sec) in enumerate(res):
            for fold, (sc, r) in zip(FOLDS, s):
                w.writerow([f"kr{rank:03d}", "kernel_ridge", str(cfg), fold[0], round(sc, 5), *r.values(), round(sec / 3, 1), "cpu"])
    for m, cfg, s, sec in res[:6]:
        print(round(m, 4), [round(x[0], 4) for x in s], cfg)
    for k in ("lin", "rbf", "both"):
        b = next(r for r in res if r[1].get("kernel", "lin") == k)
        print("best", k, round(b[0], 4), b[1], b[2][-1][1])
