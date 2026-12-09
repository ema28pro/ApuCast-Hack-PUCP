"""Combine regional kernels (CPU) with the Kaggle neural members. Decision on dev folds (leave-one-fold-out);
holdout is checked once for the chosen set; then the full-data submission is written."""
import json
import numpy as np
import pandas as pd
from common import *
import amre_train as A
import ultra_probe as U

pool = {**U.CONFIGS, **U.SWEEP}
REG = ["A_mix", "A_mix_past", "A_rbf", "A_mix_regional", "U_clock", "U_regional", "U_narrow",
       "S_grid43", "S_loc100", "S_grid54", "S_amre_grid43"]
NN = ["rs19", "rs25", "rs20", "rs10", "rs15"]
OOF = ROOT / "kaggle_output" / "main" / "amre_state" / "oof"
CACHE = ROOT / "results" / "cache"; CACHE.mkdir(exist_ok=True)
D = U.D


def rows(fold):
    trn, val = D.masks(fold)
    return trn, val[D.stamp[val].hour % 3 == 0]


def get(name, fold):
    if name in NN:
        seeds = range(3) if fold == "full" else [0]
        return np.mean([np.load(OOF / f"{name}__{fold}__s{s}.npz")["q"].astype(np.float32) * A.Q_STEP + A.Q_OFF for s in seeds], 0)
    f = CACHE / f"{name}__{fold}.npy"
    if not f.exists():
        np.save(f, U.predict(*rows(fold), pool[name]))
    return np.load(f)


truth = {f: D.Y[rows(f)[1]].numpy() for f in list(A.DEV_FOLDS) + ["holdout"]}


def weights(names, folds):
    W = np.zeros((len(names), 4))
    for v in range(4):
        off = float(A.Q_OFF[v])
        y = np.concatenate([truth[f][..., v].ravel() for f in folds]).astype(np.float64) - off
        M = np.stack([np.concatenate([get(n, f)[..., v].ravel() for f in folds]) for n in names]).astype(np.float64) - off
        W[:, v] = A.simplex_weights(M, y, 1500)
    W[W < 0.02] = 0
    return W / W.sum(0)


def blend(names, W, fold):
    out = 0
    for i, n in enumerate(names):
        if W[i].sum() > 0:
            out = out + get(n, fold) * W[i].astype(np.float32)
    return out


report = {"lofo": {}}
folds = list(A.DEV_FOLDS)
for tag, names in {"regional": REG, "neural+kr": NN + ["A_mix"], "combined": REG + NN}.items():
    res = {h: score(blend(names, weights(names, [f for f in folds if f != h]), h), truth[h])[0] for h in folds}
    report["lofo"][tag] = {**res, "mean": float(np.mean(list(res.values())))}
    print(tag, {k: round(v, 4) for k, v in report["lofo"][tag].items()}, flush=True)
chosen = max(report["lofo"], key=lambda k: report["lofo"][k]["mean"])
names = {"regional": REG, "neural+kr": NN + ["A_mix"], "combined": REG + NN}[chosen]
W = weights(names, folds)
s, r = score(blend(names, W, "holdout"), truth["holdout"])
report.update(chosen=chosen, holdout={"score": s, "rmse": r},
              weights={n: dict(zip(VARS, W[i].round(3).tolist())) for i, n in enumerate(names) if W[i].sum() > 0})

F = blend(names, W, "full"); F[..., 0] = F[..., 0].clip(0, 100)
test = rows("full")[1]
sample = pd.read_csv(find("sample_submission.csv"))
parts = sample["id"].str.split("_", expand=True)
pos = {D.stamp[i].strftime("%Y%m%d%H"): k for k, i in enumerate(test)}
ti = parts[0].map(pos).values.astype(int); row, col = parts[1].values.astype(int), parts[2].values.astype(int)
sub = pd.DataFrame({"id": sample["id"]})
for v, n in enumerate(VARS):
    sub[n] = F[ti, row, col, v].astype(np.float64).round(3)
assert list(sub.columns) == list(sample.columns) and len(sub) == 646800 and np.isfinite(sub[VARS].values).all()
assert sub["RH"].between(0, 100).all() and sub["T"].between(220, 340).all() and sub[["U", "V"]].abs().values.max() < 60
sub.to_csv(ROOT / "submissions" / "sub03_combined.csv", index=False)
prev = pd.read_csv(ROOT / "submissions" / "sub02_regional_ensemble.csv")
report["diff_vs_sub02"] = float(np.mean([np.sqrt(((sub[v] - prev[v]) ** 2).mean()) / SCALE[i] for i, v in enumerate(VARS)]))
(ROOT / "results" / "combined.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, separators=(",", ":")))
