"""Per-pixel LightGBM on the GFS->WRF residual (CPU). Diverse w.r.t. the CNN family.

python gbdt.py --id G01 [--px 384] [--trees 600] [--leaves 63] [--tau 0] [--cuts O3] [--final]
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import lightgbm as lgb
import numpy as np

import lab

WIN = (-6, -3, 0, 3, 6)


def build(D: lab.Data, tl_idx: np.ndarray, pix: np.ndarray | None, stat: np.ndarray) -> np.ndarray:
    """Rows = (time, pixel). pix: (n_t, n_px) flat pixel ids per time, or None for all 2450."""
    n = len(D.timeline)
    nt = len(tl_idx)
    if pix is None:
        pix = np.tile(np.arange(2450), (nt, 1))
    npx = pix.shape[1]
    Gf = D.G.reshape(n, 2450, 4)
    feats = []
    for k in WIN:
        j = np.clip(tl_idx + k, 0, n - 1)
        feats.append(Gf[j[:, None], pix])                                   # (nt,npx,4)
    d0 = np.maximum(tl_idx - D.hour[tl_idx], 0)
    feats.append(Gf[d0[:, None], pix])
    # regional context from raw GFS (domain mean and N-S / E-W gradients) at t
    X = D.X[tl_idx]                                                         # (nt,17,13,4)
    reg = np.concatenate([X.mean((1, 2)), X[:, :6].mean((1, 2)) - X[:, -6:].mean((1, 2)),
                          X[:, :, :5].mean((1, 2)) - X[:, :, -5:].mean((1, 2))], 1)  # (nt,12)
    feats.append(np.repeat(reg[:, None, :], npx, 1))
    h = D.hour[tl_idx].astype(np.float32)
    tf = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), h], 1)
    feats.append(np.repeat(tf[:, None, :], npx, 1))
    feats.append(stat.reshape(2450, -1)[pix])
    return np.concatenate(feats, 2).reshape(nt * npx, -1).astype(np.float32)


def weights(D: lab.Data, idx: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        return np.ones(len(idx))
    tt = [dt.datetime.strptime(s, "%Y%m%d%H") for s in D.t_train[idx]]
    age = np.array([(tt[-1] - x).total_seconds() / 86400 for x in tt])
    return np.exp(-age / tau)


def fit_predict(D, cfg, fit_idx, pred_tl_list, seed=0):
    rng = np.random.default_rng(seed)
    stat = lab.static_features(D.static)
    tl = D.tr_idx[fit_idx]
    pix = np.stack([rng.choice(2450, cfg["px"], replace=False) for _ in range(len(fit_idx))])
    Xf = build(D, tl, pix, stat)
    G = D.G.reshape(len(D.timeline), 2450, 4)
    Yf = D.Y.reshape(len(D.t_train), 2450, 4)
    R = (Yf[fit_idx[:, None], pix] - G[tl[:, None], pix]).reshape(-1, 4)
    w = np.repeat(weights(D, fit_idx, cfg["tau"]), cfg["px"])
    Xp = [build(D, p, None, stat) for p in pred_tl_list]
    outs = [np.zeros((len(p) * 2450, 4), np.float32) for p in pred_tl_list]
    for v in range(4):
        m = lgb.LGBMRegressor(n_estimators=cfg["trees"], learning_rate=cfg["lr"], num_leaves=cfg["leaves"],
                              min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                              reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=6)
        m.fit(Xf, R[:, v], sample_weight=w)
        for o, X in zip(outs, Xp):
            o[:, v] = m.predict(X)
    res = []
    for o, p in zip(outs, pred_tl_list):
        out = G[p] + o.reshape(len(p), 2450, 4)
        out = out.reshape(len(p), 70, 35, 4)
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        res.append(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--px", type=int, default=384)
    ap.add_argument("--trees", type=int, default=600)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--cuts", default="O3")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    cfg = {"px": a.px, "trees": a.trees, "leaves": a.leaves, "lr": a.lr, "tau": a.tau, "window": list(WIN),
           "notes": a.notes}
    D = lab.Data()
    metrics, oof = {}, {}
    for cut in a.cuts.split(","):
        t0 = time.time()
        tr, cal, ev = D.split(cut)
        fit = np.concatenate([tr, cal])  # trees: no early stopping, fixed size
        (p,) = fit_predict(D, cfg, fit, [D.tr_idx[ev]])
        s, r = lab.skill(p, D.Y[ev])
        metrics[cut] = {"skill": round(s, 5), "rmse": [round(x, 5) for x in r]}
        oof[cut] = p
        print(f"[{a.id}] {cut} eval skill={s:.5f} rmse={np.round(r, 4).tolist()} ({time.time()-t0:.0f}s)", flush=True)
    test = None
    if a.final:
        (test,) = fit_predict(D, cfg, np.arange(len(D.t_train)), [D.tg_idx])
        print(f"[{a.id}] final test {test.shape}", flush=True)
    lab.save_run(a.id, "lightgbm_pixel", cfg, metrics, oof, test)


if __name__ == "__main__":
    main()
