"""Compact dataset analysis + CPU reference baselines. Writes results/eda.json."""
import json
import numpy as np
import pandas as pd
from common import *

tr, te, st = load("train"), load("test"), static()
X, Y, t, Xte, tte = tr["X"], tr["Y"], tr["times"], te["X"], te["times"]
out = {}

# integrity
out["finite"] = {k: bool(np.isfinite(a).all()) for k, a in [("X", X), ("Y", Y), ("Xte", Xte)]}
out["vars_static"] = st["vars"].tolist()
for name, a in [("X", X), ("Y", Y), ("Xte", Xte)]:
    out[f"stats_{name}"] = {v: [round(float(f(a[..., i])), 2) for f in (np.min, np.mean, np.max, np.std)]
                            for i, v in enumerate(VARS)}
for name, tt in [("train", t), ("test", tte)]:
    d = pd.to_datetime(tt, format="%Y%m%d%H")
    gap = d.to_series().diff().dropna()
    out[f"time_{name}"] = {"n": len(d), "start": str(d[0]), "end": str(d[-1]),
                           "sorted_unique": bool(d.is_monotonic_increasing and d.is_unique),
                           "gaps": [(str(i), str(g)) for i, g in gap[gap > pd.Timedelta("1h")].items()]}
ids = pd.read_csv(find("sample_submission.csv"), usecols=["id"])["id"]
et = ids.str.split("_").str[0]
out["submission"] = {"rows": len(ids), "eval_hours": int(et.nunique()), "hours_utc": sorted(et.str[-2:].unique()),
                     "all_in_test": bool(et.isin(tte).all()), "unique": bool(ids.is_unique)}
dem = st["dem"]
out["grid"] = {k: [float(st[k][0]), float(st[k][-1]), len(st[k])] for k in ["wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons"]}

# orientation check: correlation of interpolated GFS with WRF mean map, true vs flipped
I = interp_to_wrf(X, st)
orient = {}
for i, v in enumerate(VARS):
    orient[v] = {"as_doc": round(float(np.corrcoef(I[..., i].ravel(), Y[..., i].ravel())[0, 1]), 3),
                 "Y_flipped_ns": round(float(np.corrcoef(I[..., i].ravel(), Y[:, ::-1, :, i].ravel())[0, 1]), 3)}
out["corr_gfs_wrf"] = orient
out["corr_dem_meanmap"] = {v: [round(float(np.corrcoef(dem.ravel(), Y.mean(0)[..., i].ravel())[0, 1]), 3),
                               round(float(np.corrcoef(dem[::-1].ravel(), Y.mean(0)[..., i].ravel())[0, 1]), 3)]
                           for i, v in enumerate(VARS)}

# monthly drift
mon = np.array([k[4:6] for k in t]); mte = np.array([k[4:6] for k in tte])
Ite = interp_to_wrf(Xte, st)
out["monthly_wrf_mean"] = {m: np.round(Y[mon == m].mean((0, 1, 2)), 2).tolist() for m in np.unique(mon)}
out["monthly_gfs_mean"] = {**{m: np.round(I[mon == m].mean((0, 1, 2)), 2).tolist() for m in np.unique(mon)},
                           **{m + "_test": np.round(Ite[mte == m].mean((0, 1, 2)), 2).tolist() for m in np.unique(mte)}}

# diurnal variability of target
h = hours(t)
out["diurnal_wrf_mean"] = {int(k): np.round(Y[h == k].mean((0, 1, 2)), 2).tolist() for k in range(0, 24, 3)}


def clim(Yt, ht):
    return np.stack([Yt[ht == k].mean(0) for k in range(24)])


def features(I_, times):
    """Per-sample features for per-pixel ridge: GFS at t, t-3, t+3 at that pixel + hour harmonics."""
    d = pd.to_datetime(times, format="%Y%m%d%H"); pos = {k: i for i, k in enumerate(d)}
    stack = [I_]
    for lag in (-3, 3):
        idx = np.array([pos.get(k + pd.Timedelta(hours=lag), i) for i, k in enumerate(d)])
        stack.append(I_[idx])
    a = 2 * np.pi * hours(times) / 24
    hh = np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1).astype(np.float32)
    return stack, hh


stack, hh = features(I, t)
res = {}
for fold in FOLDS:
    trm, vam = split(t, fold)
    C = clim(Y[trm], h[trm])
    r = {}
    r["climatology"] = score(C[h[vam]], Y[vam], t[vam])
    r["raw_gfs"] = score(I[vam], Y[vam], t[vam])
    bias = np.stack([(Y[trm & (h == k)] - I[trm & (h == k)]).mean(0) for k in range(24)])
    r["gfs_bias_by_hour"] = score(I[vam] + bias[h[vam]], Y[vam], t[vam])
    for single, label in [(True, "ridge_t"), (False, "ridge_t_pm3")]:
        feats = stack[:1] if single else stack
        # predict the anomaly vs hourly climatology from GFS anomalies, per pixel
        Z = np.concatenate(feats, -1)
        n = len(t)
        Zm = Z[trm].mean(0); Zs = Z[trm].std(0) + 1e-6
        Z = (Z - Zm) / Zs
        H = np.broadcast_to(hh[:, None, None, :], (n,) + Y.shape[1:3] + (hh.shape[1],))
        A = np.concatenate([Z, H, np.ones(H.shape[:3] + (1,), np.float32)], -1)
        for lam in (30.0, 300.0):
            P = np.empty_like(Y[vam])
            for row in range(Y.shape[1]):
                Atr = A[trm, row].transpose(1, 0, 2).astype(np.float64)   # (35, ntr, F)
                Ytr_ = (Y[trm, row] - C[h[trm], row]).transpose(1, 0, 2)
                G = Atr.transpose(0, 2, 1) @ Atr + lam * np.eye(A.shape[-1])
                W = np.linalg.solve(G, Atr.transpose(0, 2, 1) @ Ytr_)
                P[:, row] = (A[vam, row].transpose(1, 0, 2) @ W).transpose(1, 0, 2) + C[h[vam], row]
            P[..., 0] = np.clip(P[..., 0], 0, 100)
            r[f"{label}_lam{int(lam)}"] = score(P, Y[vam], t[vam])
    res[fold[0]] = r
    print(fold[0], {k: round(v[0], 4) for k, v in r.items()}, flush=True)
out["cpu_baselines"] = res
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "eda.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "cpu_baselines"}, separators=(",", ":")))
for k, v in res["jun_a"].items():
    print(k, v)
