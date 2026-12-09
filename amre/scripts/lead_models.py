"""Lead-time specialists: one model per hour since the daily WRF restart, fed with the state now, the 00 UTC initial
state and the mean forcing in between. Compared per hour and as extra ensemble members (dev folds + April)."""
import json
import numpy as np
import pandas as pd
from common import *
import init_hour2 as H2
from init_hour import X, Y, t, h, ridge_pixels
import amre_train as A
import combine_lib as C
import stack

d = pd.to_datetime(t, format="%Y%m%d%H"); pos = {x: i for i, x in enumerate(d)}; n = len(t)
day0 = np.array([pos.get(x.normalize(), i) for i, x in enumerate(d)])
prev3 = np.array([pos.get(x - pd.Timedelta(hours=3), i) for i, x in enumerate(d)])
since = np.empty_like(X)
for i, x in enumerate(d):  # mean GFS from the day's start up to now
    rows = [pos[x.normalize() + pd.Timedelta(hours=k)] for k in range(x.hour + 1) if x.normalize() + pd.Timedelta(hours=k) in pos]
    since[i] = X[rows].mean(0)
sd = X.reshape(-1, 4).std(0)
SOURCES = [X / sd, X[day0] / sd, since / sd, X[prev3] / sd]
LOCAL = np.concatenate([H2.block(s.astype(np.float32), 2) for s in SOURCES], -1)      # (n, 2450, 64)
I = interp_to_wrf(X, static())
folds = [f[0] for f in FOLDS] + ["apr"]
spans = {**{f[0]: f for f in FOLDS}, "apr": ("apr", "2024041600", "2024043023")}


def local_ridge(trm, rows, lam):
    out = np.empty((len(rows), 70, 35, 4), np.float32)
    for k in range(0, 24, 3):
        tr_, va_ = np.where(trm & (h == k))[0], np.where(h[rows] == k)[0]
        out[va_] = ridge_pixels(LOCAL[tr_], Y[tr_].reshape(len(tr_), 2450, 4), LOCAL[rows[va_]], lam).reshape(-1, 70, 35, 4)
    return out


def field_kernel(trm, rows, lam, beta=0.6):
    """Linear + RBF kernel on the whole GFS field, one fit per hour; target relative to climatology + beta * GFS anomaly."""
    out = np.empty((len(rows), 70, 35, 4), np.float32)
    mean = X[trm].mean(0)
    F = np.concatenate([((s - mean / sd) if False else (s - s[trm].mean(0))).reshape(n, -1) for s in SOURCES[:3]], 1).astype(np.float64)
    F /= np.sqrt(F.shape[1])
    for k in range(0, 24, 3):
        tr_, va_ = np.where(trm & (h == k))[0], np.where(h[rows] == k)[0]
        v = rows[va_]
        Ym, Im = Y[tr_].mean(0), I[tr_].mean(0)
        R = (Y[tr_] - Ym - beta * (I[tr_] - Im)).reshape(len(tr_), -1).astype(np.float64)
        a, b = F[tr_], F[v]
        d2 = lambda u, w: np.maximum((u ** 2).sum(1)[:, None] + (w ** 2).sum(1)[None] - 2 * u @ w.T, 0)
        med = np.median(d2(a, a)); sc = (a ** 2).sum(1).mean()
        K = 0.5 * a @ a.T / sc + 0.5 * np.exp(-d2(a, a) / med); Q = 0.5 * b @ a.T / sc + 0.5 * np.exp(-d2(b, a) / med)
        m = R.mean(0)
        P = Q @ np.linalg.solve(K + lam * np.eye(len(tr_)), R - m) + m
        out[va_] = P.reshape(-1, 70, 35, 4).astype(np.float32) + Ym + beta * (I[v] - Im)
    return out


MEMBERS = {"lead_local03": lambda a, b: local_ridge(a, b, 0.3), "lead_local2": lambda a, b: local_ridge(a, b, 2.0),
           "lead_field": lambda a, b: field_kernel(a, b, 0.1)}
res = {}
for fold in folds:
    trm = t < spans[fold][1]; rows = C.rows(fold)[1]
    for name, fn in MEMBERS.items():
        P = fn(trm, rows); P[..., 0] = P[..., 0].clip(0, 100)
        np.save(C.CACHE / f"{name}__{fold}.npy", P)
        s, _ = score(P, Y[rows])
        by = {int(k): np.round(rmse(P[h[rows] == k], Y[rows][h[rows] == k]) / SCALE, 3).tolist() for k in range(0, 24, 3)}
        res.setdefault(name, {})[fold] = {"score": s, "by_hour": by}
        print(fold, name, round(s, 4), flush=True)
dev = list(A.DEV_FOLDS)
names = [x for x in C.available(dev) if (x, "full") in C.OOF]
strength = {x: np.mean([score(C.get(x, f), C.truth(f))[0] for f in dev]) for x in names}
top = sorted(names, key=strength.get, reverse=True)[:30]


def blended(members):
    """Leave-one-fold-out blend with the 00 UTC specialist substituted."""
    out, parts = {}, {}
    for held in dev:
        P = stack.apply(members, stack.fit(members, [f for f in dev if f != held]), held)
        rows = C.rows(held)[1]; zero = h[rows] == 0; trm = t < spans[held][1]
        P[zero] = H2.specialist("e_mix", trm & (h == 0), np.isin(np.arange(n), rows[zero]))
        out[held] = score(P, C.truth(held))[0]; parts[held] = P
    return out, parts


ref, P_ref = blended(top)
res["blend_ref"] = ref
res["blend_by_hour"] = {f: {int(k): np.round(rmse(P_ref[f][h[C.rows(f)[1]] == k], C.truth(f)[h[C.rows(f)[1]] == k]) / SCALE, 3).tolist()
                            for k in range(0, 24, 3)} for f in dev}
for extra in [[m] for m in MEMBERS] + [list(MEMBERS)]:
    s, _ = blended(top + extra)
    key = "+".join(extra)
    res.setdefault("gains", {})[key] = float(np.mean([s[f] - ref[f] for f in dev]))
    print("blend gain", key, round(res["gains"][key], 5), flush=True)
(ROOT / "results" / "lead_models.json").write_text(json.dumps(res, indent=1))
mean_hour = lambda src: {k: np.round(np.mean([np.mean(src[f][k]) for f in dev]), 3) for k in range(0, 24, 3)}
print("mean RMSE/scale by hour: blend", mean_hour(res["blend_by_hour"]))
for name in MEMBERS:
    print(name, mean_hour({f: res[name][f]["by_hour"] for f in dev}))
