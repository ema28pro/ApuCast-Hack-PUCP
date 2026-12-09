"""What limits the score? Oracle blend vs leave-one-fold-out blend, error correlation between members,
and the space/time structure of the shared error. Diagnostic only (dev labels never build test predictions)."""
import json
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack

folds = list(A.DEV_FOLDS)
names = [n for n in C.available(folds) if (n, "full") in C.OOF or (C.CACHE / f"{n}__full.npy").exists()]
T = {f: C.truth(f) for f in folds}
res = {"members": len(names)}
sc = lambda P: float(np.mean([score(P[f], T[f])[0] for f in folds]))
Pl = {h: stack.apply(names, stack.fit(names, [f for f in folds if f != h]), h) for h in folds}
res["blend_lofo"] = sc(Pl)
res["blend_oracle_weights_per_fold"] = sc({h: stack.apply(names, stack.fit(names, [h], 0.001), h) for h in folds})
singles = {n: sc({f: C.get(n, f) for f in folds}) for n in names}
best = max(singles, key=singles.get); res["best_single"] = [best, singles[best]]
# error correlation (all folds, per variable) between the strongest members
top = sorted(singles, key=singles.get, reverse=True)[:12]
cor = []
for v in range(4):
    E = np.stack([np.concatenate([(C.get(n, f) - T[f])[..., v].ravel()[::7] for f in folds]) for n in top])
    c = np.corrcoef(E); cor.append(float(c[np.triu_indices(len(top), 1)].mean()))
res["mean_error_correlation_top12"] = dict(zip(VARS, np.round(cor, 3).tolist()))

E = {f: Pl[f] - T[f] for f in folds}
err = np.concatenate([E[f] for f in folds])                       # (time, 70, 35, 4)
mse = (err ** 2).mean((0, 1, 2))
dom = err.mean((1, 2))                                            # domain-mean error per step
res["share_domain_mean"] = dict(zip(VARS, np.round((dom ** 2).mean(0) / mse, 3).tolist()))
eof = {}
for v, name in enumerate(VARS):
    M = err[..., v].reshape(len(err), -1)
    s = np.linalg.svd(M, compute_uv=False) ** 2
    eof[name] = [round(float(s[:k].sum() / s.sum()), 3) for k in (1, 5, 20)]
res["error_variance_in_top_1_5_20_modes"] = eof
day = {}
for f in folds:
    t = C.D.stamp[C.rows(f)[1]]; d = t.normalize()
    for v, name in enumerate(VARS):
        m = E[f][..., v].mean((1, 2))
        daily = np.array([m[d == x].mean() for x in d])
        day.setdefault(name, []).append(float((daily ** 2).mean() / (E[f][..., v] ** 2).mean()))
res["share_daily_domain_bias"] = {k: round(float(np.mean(v)), 3) for k, v in day.items()}
# score if the blend knew, for each step, only the true domain mean of each variable
res["if_domain_mean_perfect"] = sc({f: Pl[f] - E[f].mean((1, 2), keepdims=True) for f in folds})
res["if_daily_mean_perfect"] = sc({f: Pl[f] - np.stack([E[f][C.D.stamp[C.rows(f)[1]].normalize() == x].mean((0, 1, 2)) for x in C.D.stamp[C.rows(f)[1]].normalize()])[:, None, None, :] for f in folds})
(ROOT / "results" / "ceiling.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
