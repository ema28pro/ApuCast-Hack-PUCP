"""Can the 00 UTC specialist be made sharper? Trees shared by all pixels correct what the per-pixel ridge leaves
(nonlinear vertical adjustment depending on terrain). Residuals for training come from leave-days-out ridge fits."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
import init_hour2 as H2
from init_hour import X, Y, t, h, FOLDS_

st = static(); dem = st["dem"]
I = interp_to_wrf(X, st)
gy, gx = np.gradient(dem)


def smooth(a, k):
    p = k // 2; b = np.pad(a, p, mode="edge")
    return np.mean([b[i:i + a.shape[0], j:j + a.shape[1]] for i in range(k) for j in range(k)], 0)


# elevation relative to surroundings at the coarse model's scale carries the vertical adjustment
terr = np.stack([dem, gy, gx, dem - smooth(dem, 9), dem - smooth(dem, 21), np.repeat(st["wrf_lats"][:, None], 35, 1),
                 np.repeat(st["wrf_lons"][None], 70, 0)], -1).reshape(2450, -1).astype(np.float32)


def table(rows, P):
    n = len(rows)
    return np.concatenate([I[rows].reshape(n, 2450, 4), P.reshape(n, 2450, 4), (P - I[rows]).reshape(n, 2450, 4),
                           np.broadcast_to(terr, (n,) + terr.shape)], -1).reshape(n * 2450, -1)


out = {}
for fold in FOLDS_:
    trm, vam = split(t, fold); tr_ = np.where(trm & (h == 0))[0]; va_ = np.where(vam & (h == 0))[0]
    mask = lambda rows: np.isin(np.arange(len(t)), rows)
    oof = np.empty((len(tr_), 70, 35, 4), np.float32)
    for part in np.array_split(np.arange(len(tr_)), 8):
        keep = np.setdiff1d(np.arange(len(tr_)), part)
        oof[part] = H2.specialist("e_mix", mask(tr_[keep]), mask(tr_[part]))
    P = H2.specialist("e_mix", mask(tr_), mask(va_))
    A, B = table(tr_, oof), table(va_, P)
    pick = np.random.RandomState(0).choice(len(A), min(len(A), 150000), replace=False)
    res = (Y[tr_] - oof).reshape(-1, 4)
    Q = P.copy()
    for v in range(4):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=500,
                                          early_stopping=False, random_state=0).fit(A[pick], res[pick, v])
        Q[..., v] += m.predict(B).reshape(len(va_), 70, 35).astype(np.float32)
    Q[..., 0] = Q[..., 0].clip(0, 100)
    a, b = rmse(P, Y[va_]) / SCALE, rmse(Q, Y[va_]) / SCALE
    out[fold[0]] = {"ridge": a.round(4).tolist(), "boosted": b.round(4).tolist()}
    print(fold[0], "ridge", a.round(4), "boosted", b.round(4), flush=True)
    (ROOT / "results" / "init_boost.json").write_text(json.dumps(out, indent=1))
r = np.mean([v["ridge"] for v in out.values()], 0); b = np.mean([v["boosted"] for v in out.values()], 0)
print("mean ridge", r.round(4), "boosted", b.round(4))
