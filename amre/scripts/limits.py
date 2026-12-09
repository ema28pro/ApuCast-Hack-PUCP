"""How much of the error is correctable? (1) Learning curve: score vs share of training days (same validation).
(2) How persistent is the shared error inside a daily run (state we cannot see from GFS)?"""
import json
import numpy as np
from common import *
import amre_train as A
import combine_lib as C

folds = list(A.DEV_FOLDS)
B = A.CFG["kernels"]["rk_grid43"]
BEST = {**B, "beta": 0.6, "extra": True, "base_days": 21}
D = C.D
out = {"curve": {}}
day = np.array([t[:8] for t in D.t])
for share in (0.25, 0.5, 0.75):
    s = []
    for f in folds:
        trn, rows = C.rows(f)
        days = np.unique(day[trn]); rng = np.random.RandomState(0)
        recent = days[-10:]                                     # always keep the latest days: isolates sample size
        keep = set(recent) | set(rng.choice(days[:-10], int(share * len(days)) - 10, replace=False))
        sub = trn[np.isin(day[trn], list(keep))]
        s.append(score(A.kernel_fit_predict(D, sub, rows, BEST).numpy(), C.truth(f))[0])
    out["curve"][share] = s
    print("share", share, np.round(s, 4), round(float(np.mean(s)), 4), flush=True)
    (ROOT / "results" / "limits.json").write_text(json.dumps(out, indent=1))
out["curve"][1.0] = [score(C.get("k_best", f), C.truth(f))[0] for f in folds]
print("share 1.0", np.round(out["curve"][1.0], 4), round(float(np.mean(out["curve"][1.0])), 4))
# error persistence inside a run: correlation of the error field at hour h and h-3 of the same day
cor = {}
for f in folds:
    E = C.get("k_arc", f) - C.truth(f); st = D.stamp[C.rows(f)[1]]
    pos = {t: i for i, t in enumerate(st)}
    pairs = [(i, pos[t - np.timedelta64(3, "h")]) for i, t in enumerate(st) if t.hour >= 6 and t - np.timedelta64(3, "h") in pos]
    a, b = np.array(pairs).T
    cor[f] = [float(np.corrcoef(E[a][..., v].ravel(), E[b][..., v].ravel())[0, 1]) for v in range(4)]
out["error_correlation_3h"] = dict(zip(VARS, np.round(np.mean(list(cor.values()), 0), 3).tolist()))
print("error correlation 3 h apart", out["error_correlation_3h"])
(ROOT / "results" / "limits.json").write_text(json.dumps(out, indent=1))
