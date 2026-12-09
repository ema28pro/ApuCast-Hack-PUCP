"""AMRE + regional-kernel ensemble: weights from dev folds only, ONE holdout check, then full-data submission."""
import json
import numpy as np
import pandas as pd
from common import *
import amre_train as A
import ultra_probe as U

pool = {**U.CONFIGS, **U.SWEEP}
names = ["A_mix", "A_mix_past", "A_rbf", "A_mix_regional", "U_clock", "U_regional", "U_narrow",
         "S_grid43", "S_loc100", "S_grid54", "S_amre_grid43"]
D = U.D
eval_rows = lambda idx: idx[D.stamp[idx].hour % 3 == 0]
preds, truth = {}, {}
for fold in A.DEV_FOLDS:
    trn, val = D.masks(fold); val = eval_rows(val); truth[fold] = D.Y[val].numpy()
    for n in names:
        preds[n, fold] = U.predict(trn, val, pool[n])
    print("dev done", fold, flush=True)
W = np.zeros((len(names), 4))
for v in range(4):
    off = float(A.Q_OFF[v])
    y = np.concatenate([truth[f][..., v].ravel() for f in A.DEV_FOLDS]).astype(np.float64) - off
    M = np.stack([np.concatenate([preds[n, f][..., v].ravel() for f in A.DEV_FOLDS]) for n in names]).astype(np.float64) - off
    W[:, v] = A.simplex_weights(M, y, 1500)
W[W < 0.02] = 0; W /= W.sum(0)
used = [i for i in range(len(names)) if W[i].sum() > 0]
blend = lambda P: np.stack([sum(W[i, v] * P[names[i]][..., v] for i in used) for v in range(4)], -1)
report = {"members": [names[i] for i in used], "weights": {names[i]: dict(zip(VARS, W[i].round(3).tolist())) for i in used},
          "dev_optimistic": {f: score(blend({n: preds[n, f] for n in names}), truth[f])[0] for f in A.DEV_FOLDS}}

trn, val = D.masks("holdout"); val = eval_rows(val)
P = {names[i]: U.predict(trn, val, pool[names[i]]) for i in used}
s, r = score(blend(P), D.Y[val].numpy()); report["holdout"] = {"score": s, "rmse": r}
print("holdout", s, r, flush=True)

trn, test = D.masks("full"); test = eval_rows(test)
P = {names[i]: U.predict(trn, test, pool[names[i]]) for i in used}
F = blend(P); F[..., 0] = F[..., 0].clip(0, 100)
sample = pd.read_csv(find("sample_submission.csv"))
parts = sample["id"].str.split("_", expand=True)
pos = {D.stamp[i].strftime("%Y%m%d%H"): k for k, i in enumerate(test)}
ti = parts[0].map(pos).values.astype(int); row, col = parts[1].values.astype(int), parts[2].values.astype(int)
sub = pd.DataFrame({"id": sample["id"]})
for v, name in enumerate(VARS):
    sub[name] = F[ti, row, col, v].astype(np.float64).round(3)
assert list(sub.columns) == list(sample.columns) and len(sub) == 646800 and np.isfinite(sub[VARS].values).all()
assert sub["RH"].between(0, 100).all() and sub["T"].between(220, 340).all()
out = ROOT / "submissions" / "sub02_regional_ensemble.csv"; sub.to_csv(out, index=False)
old = pd.read_csv(ROOT / "submissions" / "sub01_kernel_ensemble.csv")
report["diff_vs_sub01_in_score_units"] = float(np.mean([np.sqrt(((sub[v] - old[v]) ** 2).mean()) / SCALE[i] for i, v in enumerate(VARS)]))
(ROOT / "results" / "regional_ensemble.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, separators=(",", ":")))
