"""CPU ablation: Ultralisk v2.7 kernel ideas (own re-implementation) vs AMRE kernels, same dev folds, same metric.
Never touches the holdout. Writes results/ultra_probe.json and appends experiments/registry.csv."""
import csv, json, math, sys, time
import numpy as np
import pandas as pd
import torch
from common import *
import amre_train as A

torch.set_num_threads(8)
D = A.Data(torch.device("cpu"))
st = D.static_np
glat, glon, wlat, wlon = (st[k].astype(np.float32) for k in ["gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"])
gy, gx = np.meshgrid(glat, glon, indexing="ij")
fy, fx = (a.ravel() for a in np.meshgrid(wlat, wlon, indexing="ij"))
age_all = np.asarray(D.stamp, dtype="datetime64[h]").astype(np.int64) / 24.0


def predict(trn, val, c):
    tr, va = torch.tensor(trn), torch.tensor(val)
    li = D.lag_index(c["lags"]); L = len(c["lags"])
    if c["feat"] == "amre":
        mu = D.X[tr].mean(0); sd = D.X[tr].std((0, 1, 2))
        raw = lambda i: ((D.X[li[i]] - mu) / sd).reshape(len(i), L, -1)
    else:  # anomaly against the hourly GFS climatology of the training period
        gc = torch.stack([D.X[tr[D.hour[tr] == k]].mean(0) for k in range(24)]); sd = D.X[tr].std((0, 1, 2))
        raw = lambda i: ((D.X[li[i]] - gc[D.hour[li[i]]]) / sd).reshape(len(i), L, -1)

    def feats(i):
        a = raw(i)
        if c["feat"] == "amre":
            return a.flatten(1)
        cur = a[:, c.get("cur", L - 1)]
        return torch.cat([cur, a.mean(1), 0.5 * (a[:, -1] - a[:, 0])], 1)

    Ftr, Fva = feats(tr), feats(va)
    if c["feat"] == "ultra":
        m = Ftr.mean(0); s = Ftr.std(0, unbiased=False).clamp_min(0.15)
        Ftr, Fva = (Ftr - m) / s, (Fva - m) / s

    def kern(a, b, ha, hb):
        if c["feat"] == "amre":  # AMRE kr_mix
            a = torch.cat([a.double() / math.sqrt(a.shape[1]), 0.3 * D.harm[ha].double()], 1)
            b = torch.cat([b.double() / math.sqrt(b.shape[1]), 0.3 * D.harm[hb].double()], 1)
        else:
            a, b = a.double(), b.double()
        dot = a @ b.T
        if c["feat"] != "amre":
            dot = dot / a.shape[1]
            d2 = (a.pow(2).mean(1)[:, None] + b.pow(2).mean(1)[None] - 2 * dot).clamp_min(0)
            return 0.5 * dot + 0.25 * dot.pow(2) + 0.25 * torch.exp(-d2 / 2)
        d2 = (a.pow(2).sum(1)[:, None] + b.pow(2).sum(1)[None] - 2 * a @ b.T).clamp_min(0)
        if not hasattr(kern, "med"):
            kern.med = d2.median(); kern.s = dot.diagonal().mean()
        return 0.5 * dot / kern.s + 0.5 * torch.exp(-c.get("gamma", 1.0) * d2 / kern.med)

    clock = torch.ones(1)
    C = D.Y[tr]; C = torch.stack([C[D.hour[tr] == k].mean(0) for k in range(24)])
    R = D.Y[tr] - C[D.hour[tr]]
    scale = R.std(0).clamp_min(1e-6) if c.get("pixel_scale") else torch.ones(1)
    R = (R / scale).reshape(len(tr), 2450, 4).double()
    age = torch.tensor(age_all[trn].max() - age_all[trn] + 1)
    reg = c["lam"] * (torch.exp(age / c["days"]) if c.get("days") else torch.ones(len(trn), dtype=torch.float64))
    floor = c.get("hour_floor")
    hk = lambda i, j: 1.0 if floor is None else floor + (1 - floor) * (1 + torch.cos((D.hour[i][:, None] - D.hour[j][None]).double() * math.pi / 12)) / 2

    def solve(K, Q, T):
        K = (K + K.T) / 2; K.diagonal().add_(reg)
        mean = T.mean(0) if c.get("center") else 0
        return Q @ torch.cholesky_solve(T - mean, torch.linalg.cholesky(K)) + mean

    if hasattr(kern, "med"):
        del kern.med
    G, Q = kern(Ftr, Ftr, tr, tr), kern(Fva, Ftr, va, tr)
    Ck, Cq = hk(tr, tr), hk(va, tr)
    if not c.get("sigma"):
        P = solve(G * Ck, Q * Cq, R.reshape(len(tr), -1)).reshape(len(va), 2450, 4)
    else:  # six overlapping sectors, GFS predictors weighted by distance to the sector centre
        P = torch.zeros((len(va), 2450, 4), dtype=torch.float64); total = np.zeros(2450)
        reps = Ftr.shape[1] // (17 * 13 * 4)
        ny, nx = c.get("sectors", (3, 2))
        for cy in np.linspace(wlat[0], wlat[-1], ny):
            for cx in np.linspace(wlon[0], wlon[-1], nx):
                w = np.exp(-0.5 * ((gy - cy) ** 2 + (gx - cx) ** 2) / c["sigma"] ** 2); w = np.sqrt(w / w.mean())
                w = torch.tensor(np.tile(np.repeat(w.ravel(), 4), reps), dtype=torch.float32)
                med = getattr(kern, "med", None); s = getattr(kern, "s", None)
                if med is not None:
                    del kern.med
                Kl, Ql = kern(Ftr * w, Ftr * w, tr, tr), kern(Fva * w, Ftr * w, va, tr)
                loc = c["local"]
                blend = np.maximum(1 - np.abs(fy - cy) / ((wlat[-1] - wlat[0]) / (ny - 1)), 0) * np.maximum(1 - np.abs(fx - cx) / ((wlon[-1] - wlon[0]) / (nx - 1)), 0)
                ids = np.flatnonzero(blend > 1e-6); b = torch.tensor(blend[ids])
                p = solve(((1 - loc) * G + loc * Kl) * Ck, ((1 - loc) * Q + loc * Ql) * Cq, R[:, ids].reshape(len(tr), -1))
                P[:, ids] += p.reshape(len(va), len(ids), 4) * b[None, :, None]; total[ids] += blend[ids]
        P /= torch.tensor(total)[None, :, None]
    P = (P.float().reshape(len(va), 70, 35, 4) * scale + C[D.hour[va]]).numpy()
    P[..., 0] = P[..., 0].clip(0, 100)
    return P


amre = dict(feat="amre", lags=[-6, -3, 0, 3], lam=0.3, gamma=1.0, center=True)
amre_past = {**amre, "lags": [-6, -3, -1, 0]}
ultra = dict(feat="ultra", lags=[-2, -1, 0], lam=0.05, pixel_scale=True)
clockc = {**ultra, "lam": 1.2, "days": 90, "hour_floor": 0.4}
CONFIGS = {
    # AMRE references
    "A_mix": amre, "A_mix_past": amre_past,
    "A_rbf": dict(feat="amre", lags=[0], lam=0.1, gamma=0.2, center=True),
    # one Ultralisk idea at a time on top of AMRE
    "A_mix_recency": {**amre, "days": 90}, "A_mix_hour": {**amre, "hour_floor": 0.4},
    "A_mix_pixscale": {**amre, "pixel_scale": True},
    "A_mix_regional": {**amre, "sigma": 0.65, "local": 0.7},
    # Ultralisk components as published
    "U_kernel": ultra, "U_clock": clockc,
    "U_regional": {**clockc, "sigma": 0.65, "local": 0.7}, "U_narrow": {**clockc, "sigma": 0.4, "local": 0.85},
    # hybrids: Ultralisk ideas with AMRE's temporal window (includes t+3)
    "H_clock_future": {**clockc, "lags": [-3, 0, 3], "cur": 1},
    "H_narrow_future": {**clockc, "lags": [-3, 0, 3], "cur": 1, "sigma": 0.4, "local": 0.85},
}

N = {**clockc, "sigma": 0.4, "local": 0.85}
SWEEP = {
    "S_sig25": {**N, "sigma": 0.25}, "S_sig30": {**N, "sigma": 0.3}, "S_loc100": {**N, "local": 1.0},
    "S_lam06": {**N, "lam": 0.6}, "S_lam24": {**N, "lam": 2.4}, "S_days45": {**N, "days": 45}, "S_days999": {**N, "days": None},
    "S_nohour": {**N, "hour_floor": None}, "S_grid43": {**N, "sectors": (4, 3), "sigma": 0.3},
    "S_grid54": {**N, "sectors": (5, 4), "sigma": 0.25, "local": 0.95},
    "S_lags5": {**N, "lags": [-6, -3, -2, -1, 0]}, "S_futw": {**N, "lags": [-2, -1, 0, 1, 2], "cur": 2},
    "S_amre_narrow": {**amre, "sigma": 0.4, "local": 0.85, "days": 90},
    "S_amre_grid43": {**amre, "sigma": 0.3, "local": 0.9, "sectors": (4, 3), "lags": [-3, 0]},
}
if "--sweep" in sys.argv:
    CONFIGS = {"U_narrow": CONFIGS["U_narrow"], **SWEEP}

if __name__ == "__main__":
    preds, scores, truth = {}, {}, {}
    reg = open(ROOT / "experiments" / "registry.csv", "a", newline=""); w = csv.writer(reg)
    for fold in A.DEV_FOLDS:
        trn, val = D.masks(fold); val = val[D.stamp[val].hour % 3 == 0]
        truth[fold] = D.Y[val].numpy()
        for name, c in CONFIGS.items():
            t0 = time.time(); P = predict(trn, val, c)
            s, r = score(P, truth[fold]); preds[name, fold] = P
            scores.setdefault(name, {})[fold] = s
            w.writerow([name, "ultra_probe", str(c), fold, round(s, 5), *r.values(), round(time.time() - t0, 1), "cpu"]); reg.flush()
            print(fold, name, round(s, 4), f"{time.time() - t0:.0f}s", flush=True)
    sets = {"amre": ["A_mix", "A_rbf", "A_mix_past"], "ultralisk": ["U_kernel", "U_clock", "U_regional", "U_narrow"],
            "union": list(CONFIGS), "past_only": ["A_mix_past", "U_kernel", "U_clock", "U_regional", "U_narrow"]}
    out = {"scores": {n: {**d, "mean": float(np.mean(list(d.values())))} for n, d in scores.items()}, "ensembles": {}}
    folds = list(A.DEV_FOLDS)
    for tag, names in ({"sweep": list(CONFIGS)} if "--sweep" in sys.argv else sets).items():  # weights fitted on two folds, scored on the third
        res = []
        for held in folds:
            fit = [f for f in folds if f != held]; W = []
            for v in range(4):
                off = float(A.Q_OFF[v])
                y = np.concatenate([truth[f][..., v].ravel() for f in fit]).astype(np.float64) - off
                M = np.stack([np.concatenate([preds[n, f][..., v].ravel() for f in fit]) for n in names]).astype(np.float64) - off
                W.append(A.simplex_weights(M, y))
            P = np.stack([sum(W[v][i] * preds[n, held][..., v] for i, n in enumerate(names)) for v in range(4)], -1)
            res.append(score(P, truth[held])[0])
        out["ensembles"][tag] = {**dict(zip(folds, res)), "mean": float(np.mean(res))}
    (ROOT / "results" / ("ultra_sweep.json" if "--sweep" in sys.argv else "ultra_probe.json")).write_text(json.dumps(out, indent=1))
    for n, d in sorted(out["scores"].items(), key=lambda x: -x[1]["mean"]):
        print(f"{n:18s}", {k: round(v, 4) for k, v in d.items()})
    for n, d in out["ensembles"].items():
        print("ENSEMBLE(LOFO)", n, {k: round(v, 4) for k, v in d.items()})
