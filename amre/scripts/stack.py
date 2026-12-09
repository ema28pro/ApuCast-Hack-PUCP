"""Ensemble weights per variable and UTC hour, shrunk towards the per-variable global weights."""
import numpy as np
from common import *
import amre_train as A
import combine_lib as C

SHRINK = 0.01


def solve(G, b, prior=None, strength=0.0, iters=600):
    if strength:
        lam = strength * np.trace(G) / len(b)
        G = G + lam * np.eye(len(b)); b = b + lam * prior
    w = np.full(len(b), 1 / len(b))
    for _ in range(iters):
        g = 2 * (G @ w - b); w = w * np.exp(-0.5 * (g - g.min()) / (np.ptp(g) + 1e-12)); w /= w.sum()
    return w


class Stats:
    """Per fold, per variable, per hour: Gram matrix of member predictions (offset removed) and cross term.
    Computed with one matrix product per variable and hour (fast even with many members)."""
    cache = {}

    @classmethod
    def get(cls, names, fold):
        key = (tuple(names), fold)
        if key not in cls.cache:
            T = C.truth(fold); hours_ = C.D.stamp[C.rows(fold)[1]].hour.values
            preds = [C.get(nm, fold) for nm in names]
            G = np.zeros((4, 8, len(names), len(names))); b = np.zeros((4, 8, len(names))); n = np.zeros(8)
            for h in range(8):
                sel = hours_ == 3 * h; n[h] = sel.sum() * 70 * 35
                for v in range(4):
                    M = np.stack([(p[sel, :, :, v] - A.Q_OFF[v]).ravel() for p in preds]).astype(np.float64)
                    G[v, h] = M @ M.T
                    b[v, h] = M @ (T[sel, :, :, v] - A.Q_OFF[v]).ravel().astype(np.float64)
            cls.cache[key] = (G, b, n)
        return cls.cache[key]


def fit(names, folds, shrink=SHRINK):
    """Weights (4, 8, M)."""
    parts = [Stats.get(names, f) for f in folds]
    G = sum(p[0] for p in parts); b = sum(p[1] for p in parts); n = sum(p[2] for p in parts)
    W = np.zeros((4, 8, len(names)))
    for v in range(4):
        g = solve(G[v].sum(0) / n.sum(), b[v].sum(0) / n.sum())
        for h in range(8):
            W[v, h] = solve(G[v, h] / n[h], b[v, h] / n[h], g, shrink)
    return W


def apply(names, W, fold):
    hours_ = C.D.stamp[C.rows(fold)[1]].hour.values
    used = [i for i in range(len(names)) if W[:, :, i].max() > 1e-3]
    P = None
    for i in used:
        p = C.get(names[i], fold)
        P = np.zeros_like(p) if P is None else P
        P += p * W[:, hours_ // 3, i].T[:, None, None, :].astype(np.float32)
    total = W[:, :, used].sum(2)
    P /= total[:, hours_ // 3].T[:, None, None, :].astype(np.float32)
    P[..., 0] = P[..., 0].clip(0, 100)
    return P


def lofo(names, folds=None, shrink=SHRINK):
    folds = folds or list(A.DEV_FOLDS)
    s = {h: score(apply(names, fit(names, [f for f in folds if f != h], shrink), h), C.truth(h))[0] for h in folds}
    return {**{k: round(v, 5) for k, v in s.items()}, "mean": float(np.mean(list(s.values())))}
