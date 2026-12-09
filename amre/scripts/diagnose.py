"""Where does the combined model still fail, and do richer ensembles help? Uses cached predictions only.
All weight fitting is leave-one-dev-fold-out; the holdout is not touched."""
import json
import numpy as np
from common import *
import amre_train as A
import combine_lib as C

names = C.REG + C.NN
folds = list(A.DEV_FOLDS)
truth = {f: C.truth(f) for f in folds}
P = {f: np.stack([C.get(n, f) for n in names]) for f in folds}            # (M, T, 70, 35, 4)
clim = {f: C.clim(f) for f in folds}                                       # training climatology at eval rows
hrs = {f: C.D.stamp[C.rows(f)[1]].hour.values for f in folds}
dem = C.D.static_np["dem"]
band = np.digitize(dem, np.quantile(dem, [0.33, 0.67]))                   # low / mid / high terrain


def solve(M, y, prior_strength=0.0, prior=None):
    G = M @ M.T / y.size; b = M @ y / y.size
    if prior_strength:
        lam = prior_strength * np.trace(G) / len(M)
        G = G + lam * np.eye(len(M)); b = b + lam * prior
    w = np.full(len(M), 1 / len(M))
    for _ in range(800):
        g = 2 * (G @ w - b); w = w * np.exp(-0.5 * (g - g.min()) / (np.ptp(g) + 1e-12)); w /= w.sum()
    return w


def fit_apply(train, held, mode):
    out = np.empty(truth[held].shape, np.float32)
    for v in range(4):
        off = float(A.Q_OFF[v])
        take = lambda f, tm, sm: (P[f][:, tm][:, :, sm, v] - off, truth[f][tm][:, sm, v] - off)
        allt = {f: np.ones(len(hrs[f]), bool) for f in folds}; alls = np.ones((70, 35), bool)

        def weights(tmask, smask, **kw):
            parts = [take(f, tmask[f], smask) for f in train]
            M = np.concatenate([p[0].reshape(len(names), -1) for p in parts], 1).astype(np.float64)
            y = np.concatenate([p[1].ravel() for p in parts]).astype(np.float64)
            return solve(M, y, **kw)

        g = weights(allt, alls)
        if mode in ("global", "affine"):
            out[..., v] = np.tensordot(g, P[held][..., v], 1)
        if mode == "affine":  # pred = clim + a * (blend - clim) + b, fitted on the other folds
            x = np.concatenate([(np.tensordot(g, P[f][..., v], 1) - clim[f][..., v]).ravel() for f in train])
            r = np.concatenate([(truth[f][..., v] - clim[f][..., v]).ravel() for f in train])
            a, b = np.polyfit(x, r, 1)
            out[..., v] = clim[held][..., v] + a * (out[..., v] - clim[held][..., v]) + b
        if mode.startswith("hour"):
            for h in range(0, 24, 3):
                tm = {f: hrs[f] == h for f in folds}
                w = weights(tm, alls, prior_strength=float(mode[4:]), prior=g)
                sel = hrs[held] == h
                out[sel, :, :, v] = np.tensordot(w, P[held][:, sel][..., v], 1)
        if mode.startswith("band"):
            for k in range(3):
                w = weights(allt, band == k, prior_strength=float(mode[4:]), prior=g)
                out[:, band == k, v] = np.tensordot(w, P[held][:, :, band == k, v], 1)
        if mode.startswith("pix"):  # one weight vector per 10x7 block, shrunk to the global one
            for i in range(0, 70, 10):
                for j in range(0, 35, 7):
                    sm = np.zeros((70, 35), bool); sm[i:i + 10, j:j + 7] = True
                    w = weights(allt, sm, prior_strength=float(mode[3:]), prior=g)
                    out[:, sm, v] = np.tensordot(w, P[held][:, :, sm, v], 1)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out


res = {}
for mode in ["global", "affine", "hour0.01", "band0.01", "pix0.003", "pix0.03"]:
    s = [score(fit_apply([f for f in folds if f != h], h, mode), truth[h])[0] for h in folds]
    res[mode] = [round(x, 4) for x in s] + [round(float(np.mean(s)), 4)]
    print(mode, res[mode], flush=True)

# error anatomy of the global blend
E = {h: fit_apply([f for f in folds if f != h], h, "global") - truth[h] for h in folds}
err = np.concatenate([E[f] for f in folds]); hh = np.concatenate([hrs[f] for f in folds])
an = {"share_of_metric_loss": dict(zip(VARS, np.round(np.sqrt((err ** 2).mean((0, 1, 2))) / SCALE, 3).tolist())),
      "rmse_by_hour": {int(h): np.round(np.sqrt((err[hh == h] ** 2).mean((0, 1, 2))) / SCALE, 3).tolist() for h in range(0, 24, 3)},
      "rmse_by_terrain": {n: np.round(np.sqrt((err[:, band == k] ** 2).mean((0, 1))) / SCALE, 3).tolist()
                          for k, n in enumerate(["low", "mid", "high"])},
      "mean_bias": {f: np.round(E[f].mean((0, 1, 2)) / SCALE, 3).tolist() for f in folds},
      "stationary_bias_share_of_mse": dict(zip(VARS, np.round((err.mean(0) ** 2).mean((0, 1)) / (err ** 2).mean((0, 1, 2)), 3).tolist()))}
print(json.dumps(an))
(ROOT / "results" / "diagnose.json").write_text(json.dumps({"ensembles": res, "anatomy": an}, indent=1))
