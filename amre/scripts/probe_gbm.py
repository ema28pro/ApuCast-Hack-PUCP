"""Exploration: pooled gradient-boosted trees correcting the regional kernel pixel by pixel (terrain interactions).
Training residuals are out-of-block kernel predictions, so nothing leaks. Dev folds only."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
import amre_train as A
import combine_lib as C
import stack

D = C.D
raw = D.X.permute(0, 3, 1, 2)
static = D.static[0].numpy()                      # (S, 70, 35)
lag = D.lag_index([-6, -3, 0, 3]).numpy()
cache = C.CACHE / "base"; cache.mkdir(exist_ok=True)
INTERP = F.grid_sample(raw, D.grid.expand(len(raw), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()


def features(rows, pix, base, clim):
    """rows: sample index per training row; pix: flat pixel index per row."""
    g = INTERP.reshape(len(INTERP), 2450, 4)
    cols = [g[lag[rows, j], pix] for j in range(lag.shape[1])]
    k = base.reshape(len(base), 2450, 4)[rows, pix]
    cl = clim[D.hour.numpy()[rows]].reshape(len(rows), 2450, 4)[np.arange(len(rows)), pix] if False else clim.reshape(24, 2450, 4)[D.hour.numpy()[rows], pix]
    st = static.reshape(len(static), 2450).T[pix]
    now = cols[2]
    oro = (now[:, 2] * st[:, 2] + now[:, 3] * st[:, 1])[:, None]  # wind projected on the terrain slope
    return np.concatenate(cols + [k - cl, k - now, st, oro, D.harm.numpy()[rows]], 1).astype(np.float32)


out = {}
for fold in A.DEV_FOLDS:
    base = A.ridge_base(D, fold, cache, "regional").numpy()
    trn, val = C.rows(fold)
    clim = A.climatology(D, trn, 0).numpy()
    rng = np.random.RandomState(0); n = 900_000
    r = rng.choice(trn, n); p = rng.randint(0, 2450, n)
    Xtr = features(r, p, base, clim)
    Yres = D.Y.numpy().reshape(len(D.Y), 2450, 4)[r, p] - base.reshape(len(base), 2450, 4)[r, p]
    vr = np.repeat(val, 2450); vp = np.tile(np.arange(2450), len(val))
    Xva = features(vr, vp, base, clim)
    pred = base[val].copy()
    for v in range(4):
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=2000,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)
        m.fit(Xtr, Yres[:, v])
        pred[..., v] += m.predict(Xva).reshape(len(val), 70, 35).astype(np.float32)
        print(fold, VARS[v], "fitted", flush=True)
    pred[..., 0] = pred[..., 0].clip(0, 100)
    np.save(C.CACHE / f"gbm__{fold}.npy", pred)
    out[fold] = {"base": score(base[val], C.truth(fold)), "gbm": score(pred, C.truth(fold))}
    print(fold, "base", out[fold]["base"][0], "gbm", out[fold]["gbm"][0], flush=True)
members = C.REG + C.NN
ref, new = stack.lofo(members), stack.lofo(members + ["gbm"])
out["ensemble"] = {"without": ref, "with": new}
print("ensemble without", ref["mean"], "with", new["mean"], flush=True)
(ROOT / "results" / "probe_gbm.json").write_text(json.dumps(out, indent=1))
