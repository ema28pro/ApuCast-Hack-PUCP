"""Which calibrations are consistent on historical periods? Applied to our own out-of-fold ensemble (dev folds), always
fitting on two periods and scoring the third. Compares the team's fixed values with scales fitted per hour."""
import json
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack

folds = list(A.DEV_FOLDS)
names = list(json.loads((ROOT / "results" / "sub07m.json").read_text())["members"])
names = [n for n in names if all((n, f) in C.OOF or (C.CACHE / f"{n}__{f}.npy").exists() for f in folds)]
P = {h: stack.apply(names, stack.fit(names, [f for f in folds if f != h]), h) for h in folds}
T = {f: C.truth(f) for f in folds}
H = {f: C.D.stamp[C.rows(f)[1]].hour.values for f in folds}
base = {f: score(P[f], T[f])[0] for f in folds}
res = {}


def report(name, fn):
    d = [score(fn(f), T[f])[0] - base[f] for f in folds]
    res[name] = d
    print(f"{name:32s}", np.round(d, 5), "mean", round(float(np.mean(d)), 5), flush=True)


def wind_fixed(k):
    def fn(f):
        Q = P[f].copy(); m = H[f] != 0; Q[m, ..., 2:] *= k
        return Q
    return fn


def team(f):
    Q = P[f].copy(); m = H[f] != 0
    Q[m, ..., 0] += 1.784; Q[m, ..., 1] -= 0.122; Q[m, ..., 3] -= 0.033; Q[m, ..., 2:] *= 1.05
    Q[..., 0] = Q[..., 0].clip(0, 100)
    return Q


def fitted(per_hour, variables):
    """Least-squares scale per variable (and hour) from the other folds, shrunk 30% towards 1."""
    def fn(f):
        Q = P[f].copy(); train = [x for x in folds if x != f]
        for v in variables:
            for h in (range(3, 24, 3) if per_hour else [None]):
                sel = lambda x: (H[x] != 0) if h is None else (H[x] == h)
                num = sum(float((P[x][sel(x)][..., v] * T[x][sel(x)][..., v]).sum(dtype=np.float64)) for x in train)
                den = sum(float((P[x][sel(x)][..., v] ** 2).sum(dtype=np.float64)) for x in train)
                Q[sel(f), ..., v] *= 1 + 0.7 * (num / den - 1)
        return Q
    return fn


print("ensemble base", {f: round(v, 5) for f, v in base.items()})
for k in (1.03, 1.05, 1.08):
    report(f"wind x{k}", wind_fixed(k))
report("team calibration (all)", team)
report("wind scale fitted, global", fitted(False, [2, 3]))
report("wind scale fitted, per hour", fitted(True, [2, 3]))
(ROOT / "results" / "calib_check.json").write_text(json.dumps(res, indent=1))
