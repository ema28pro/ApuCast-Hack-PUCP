"""Does knowing the daily initial condition help the other hours?
A) persistence of the initial error: add g(hour) * (specialist00 - blend00) to later hours of the same day.
B) kernels that receive the 00 UTC GFS state as predictors. Leave-one-dev-fold-out / dev folds only."""
import json, time
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack
import init_hour2 as H2
from init_hour import h

folds = list(A.DEV_FOLDS)
names = [n for n in C.available(folds) if (n, "full") in C.OOF]
strength = {n: np.mean([score(C.get(n, f), C.truth(f))[0] for f in folds]) for n in names}
top = sorted(names, key=strength.get, reverse=True)[:30]
base, delta, hh = {}, {}, {}
for held in folds:  # blend weights from the other folds
    P = stack.apply(top, stack.fit(top, [f for f in folds if f != held]), held)
    rows = C.rows(held)[1]; fold = next(f for f in FOLDS if f[0] == held); trm, vam = split(C.D.t, fold)
    S = H2.specialist("e_mix", trm & (h == 0), vam & (h == 0))
    all00 = np.where(vam & (h == 0))[0]
    day = C.D.stamp[rows].normalize(); pos = {C.D.stamp[i]: k for k, i in enumerate(all00)}
    zero = h[rows] == 0
    D_ = np.zeros_like(P)
    lookup = {C.D.stamp[r].normalize(): S[pos[C.D.stamp[r]]] - P[j] for j, r in enumerate(rows) if h[r] == 0}
    for j, x in enumerate(day):
        if x in lookup:
            D_[j] = lookup[x]
    P[zero] = S[[pos[C.D.stamp[r]] for r in rows[zero]]]; D_[zero] = 0
    base[held], delta[held], hh[held] = P, D_, h[rows]
T = {f: C.truth(f) for f in folds}
res = {"with_specialist": {f: score(base[f], T[f])[0] for f in folds}}
after = {}
for held in folds:
    train = [f for f in folds if f != held]; P = base[held].copy(); gam = {}
    for k in range(3, 24, 3):
        for v in range(4):
            x = np.concatenate([delta[f][hh[f] == k][..., v].ravel() for f in train]).astype(np.float64)
            r = np.concatenate([(T[f] - base[f])[hh[f] == k][..., v].ravel() for f in train]).astype(np.float64)
            g = float(x @ r / (x @ x + 1e-9)); gam[f"{k}_{VARS[v]}"] = round(g, 3)
            P[hh[held] == k, ..., v] += g * delta[held][hh[held] == k][..., v]
    P[..., 0] = P[..., 0].clip(0, 100)
    after[held] = score(P, T[held])[0]
    if held == "jun_a":
        res["gamma_example"] = gam
res["with_persistence"] = after
print("specialist only", res["with_specialist"], "\n+ persistence", after, "\n", res.get("gamma_example"), flush=True)
(ROOT / "results" / "init_probe.json").write_text(json.dumps(res, indent=1))

B = A.CFG["kernels"]["rk_grid43"]
BEST = {**B, "beta": 0.6, "extra": True, "base_days": 21}
VAR = {"i_init05": {**BEST, "init": 0.5}, "i_init1": {**BEST, "init": 1.0}, "i_init1_floor": {**BEST, "init": 1.0, "hour_floor": 0.15},
       "i_init1_arc": {**BEST, "init": 1.0, "kern": "arccos", "lam": 0.6}}
ref = stack.lofo(top)["mean"]
for name, cfg in VAR.items():
    t0 = time.time(); s = []
    for f in folds:
        file = C.CACHE / f"{name}__{f}.npy"
        if not file.exists():
            np.save(file, A.kernel_fit_predict(C.D, *C.rows(f), cfg).numpy())
        s.append(score(np.load(file), T[f])[0])
    gain = stack.lofo(top + [name])["mean"] - ref
    res[name] = {"single": float(np.mean(s)), "gain": gain}
    print(name, "single", round(float(np.mean(s)), 4), "(k_best 0.4923)", "gain", round(gain, 5), f"{time.time() - t0:.0f}s", flush=True)
    (ROOT / "results" / "init_probe.json").write_text(json.dumps(res, indent=1))
