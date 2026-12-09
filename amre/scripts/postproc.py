"""Ways of combining and post-processing all available members. Every option is scored leave-one-dev-fold-out:
weights and coefficients come from the other two folds only. Holdout untouched. Writes results/postproc.json."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from common import *
import amre_train as A
import combine_lib as C
import stack

folds = list(A.DEV_FOLDS)
names = C.available(folds)
truth = {f: C.truth(f) for f in folds}
hours_ = {f: C.D.stamp[C.rows(f)[1]].hour.values // 3 for f in folds}
stamps = {f: C.D.stamp[C.rows(f)[1]] for f in folds}
clim = {f: C.clim(f) for f in folds}


def neighbours(f):
    """Row index of the evaluated step 3 h before and after (itself when missing)."""
    pos = {t: i for i, t in enumerate(stamps[f])}
    d = np.timedelta64(3, "h")
    return [np.array([pos.get(t + k * d, i) for i, t in enumerate(stamps[f])]) for k in (-1, 1)]


def ridge_weights(train, strength):
    """Stacking with free-sign weights per variable and hour, shrunk towards the simplex solution."""
    parts = [stack.Stats.get(names, f) for f in train]
    G = sum(p[0] for p in parts); b = sum(p[1] for p in parts); n = sum(p[2] for p in parts)
    prior = stack.fit(names, train)
    W = np.zeros_like(prior)
    for v in range(4):
        for h in range(8):
            g = G[v, h] / n[h]; lam = strength * np.trace(g) / len(names)
            W[v, h] = np.linalg.solve(g + lam * np.eye(len(names)), b[v, h] / n[h] + lam * prior[v, h])
    return W


def blend_signed(W, f):
    out = np.zeros_like(truth[f])
    for i, nm in enumerate(names):
        p = C.get(nm, f)
        out += (p - A.Q_OFF) * W[:, hours_[f], i].T[:, None, None, :].astype(np.float32)
    out += A.Q_OFF * (1 - W[:, hours_[f]].sum(2)).T[:, None, None, :].astype(np.float32) * 0 + A.Q_OFF
    out[..., 0] = out[..., 0].clip(0, 100)
    return out


def correction(P, train, held, kind):
    """Fit residual = sum(coef * feature) on the training folds, per variable (and hour for 'multi')."""
    def feats(f, v):
        base = P[f]
        if kind == "time":
            a, b = neighbours(f)
            return np.stack([(base[a] + base[b])[..., v] / 2 - base[..., v]], -1)
        if kind == "space":
            return np.stack([gaussian_filter(base[..., v], (0, s, s)) - base[..., v] for s in (0.7, 2.0)], -1)
        anom = base - clim[f]
        a, b = neighbours(f)
        return np.concatenate([anom / SCALE.astype(np.float32), (base[a] - base) / SCALE.astype(np.float32),
                               (base[b] - base) / SCALE.astype(np.float32)], -1)
    out = P[held].copy()
    for v in range(4):
        groups = range(8) if kind == "multi" else [None]
        X = {f: feats(f, v) for f in train + [held]}
        for g in groups:
            sel = {f: np.ones(len(hours_[f]), bool) if g is None else hours_[f] == g for f in X}
            M = np.concatenate([X[f][sel[f]].reshape(-1, X[f].shape[-1]) for f in train]).astype(np.float64)
            r = np.concatenate([(truth[f] - P[f])[sel[f]][..., v].ravel() for f in train]).astype(np.float64)
            lam = (0.05 if kind == "multi" else 1e-6) * len(r) * (M ** 2).mean()
            coef = np.linalg.solve(M.T @ M + lam * np.eye(M.shape[1]), M.T @ r)
            out[sel[held], ..., v] += X[held][sel[held]] @ coef.astype(np.float32)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out


res = {"members": len(names)}
mean = lambda s: [round(x, 5) for x in s] + [round(float(np.mean(s)), 5)]
for shrink in (0.003, 0.01, 0.05):
    r = stack.lofo(names, shrink=shrink); res[f"simplex_hour{shrink}"] = list(r.values()); print("simplex", shrink, r, flush=True)
base = {}
for held in folds:  # blend predictions for every fold, with weights from the two folds other than `held`
    train = [f for f in folds if f != held]
    W = stack.fit(names, train)
    base[held] = {f: stack.apply(names, W, f) for f in folds}
for kind in ("time", "space", "multi"):
    s = [score(correction(base[h], [f for f in folds if f != h], h, kind), truth[h])[0] for h in folds]
    res[kind] = mean(s); print(kind, res[kind], flush=True)
for strength in (0.03, 0.3):
    s = [score(blend_signed(ridge_weights([f for f in folds if f != h], strength), h), truth[h])[0] for h in folds]
    res[f"ridge{strength}"] = mean(s); print("ridge", strength, res[f"ridge{strength}"], flush=True)
(ROOT / "results" / "postproc.json").write_text(json.dumps(res, indent=1))
print("members", len(names), names)
