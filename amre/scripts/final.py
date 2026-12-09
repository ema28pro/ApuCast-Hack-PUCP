"""Build the best submission from everything available. Usage: python final.py [output name]
Weights per variable and hour (simplex) from dev folds; optional light spatial correction if it helps leave-one-fold-out;
April is only a robustness check for members that have April predictions. Never submits."""
import json, sys
import numpy as np
import pandas as pd
from common import *
import amre_train as A
import combine_lib as C
import stack
import probe3

configs = {**C.pool, **probe3.VARIANTS}
import probe4  # noqa: E402  (replaces probe3.VARIANTS, hence merged afterwards)
configs.update(probe4.P3.VARIANTS)

tag = sys.argv[1] if len(sys.argv) > 1 else "sub04"
folds = list(A.DEV_FOLDS)
names = C.available(folds)
has_full = [n for n in names if (n, "full") in C.OOF or (C.CACHE / f"{n}__full.npy").exists()]
if len(names) > 60:  # keep every network and the strongest other members: faster and less prone to overfit the weights
    strength = {n: np.mean([score(C.get(n, f), C.truth(f))[0] for f in folds]) for n in names}
    nets = [n for n in has_full if n.startswith(("rs", "r2", "r3", "r4", "f_", "coarse_", "point_", "unet_", "reg_", "e_", "e4", "e54", "raw", "fx"))]
    keep = set(nets) | set(sorted(has_full, key=strength.get, reverse=True)[:45])
    names = [n for n in names if n in keep]; has_full = [n for n in has_full if n in keep]
report = {"all_members": len(names), "with_full": len(has_full)}
a = stack.lofo(names); b = stack.lofo(has_full) if len(has_full) > 1 else {"mean": -1}
report["lofo_all"] = a; report["lofo_ready"] = b
if b["mean"] >= a["mean"] - 0.001:  # prefer members that need no extra local computation
    members = has_full
else:
    members = [n for n in names if n in has_full or n in configs]
W = stack.fit(members, folds)
used = [n for i, n in enumerate(members) if W[:, :, i].max() > 0.005]
W = stack.fit(used, folds)
report["lofo_used"] = stack.lofo(used)
report["members"] = {n: np.round(W[:, :, i].mean(1), 3).tolist() for i, n in enumerate(used)}  # mean weight per variable
print("LOFO all", a["mean"], "ready", b["mean"], "used", report["lofo_used"]["mean"], len(used), flush=True)

apr = [n for n in used if (n, "apr") in C.OOF]
old = [n for n in apr if n.startswith(("kr_", "rk_"))]
if len(apr) > len(old) > 1:
    report["april_check"] = {"old_kernels": score(stack.apply(old, stack.fit(old, folds), "apr"), C.truth("apr"))[0],
                             "with_new": score(stack.apply(apr, stack.fit(apr, folds), "apr"), C.truth("apr"))[0], "n": [len(old), len(apr)]}
    print("april", report["april_check"], flush=True)


def spatial(P):
    from scipy.ndimage import gaussian_filter
    return np.stack([np.stack([gaussian_filter(P[..., v], (0, s, s)) - P[..., v] for s in (0.7, 2.0)], -1) for v in range(4)], -2)


def coef(P, T, S):
    out = []
    for v in range(4):
        M = S[..., v, :].reshape(-1, 2).astype(np.float64); r = (T - P)[..., v].ravel().astype(np.float64)
        out.append(np.linalg.solve(M.T @ M + 1e-6 * len(r) * (M ** 2).mean() * np.eye(2), M.T @ r))
    return np.array(out, np.float32)


def fix(P, S, k):
    P = P + np.einsum("tyxvs,vs->tyxv", S, k); P[..., 0] = P[..., 0].clip(0, 100)
    return P


# does the spatial correction help when its coefficients come from other folds?
plain, corrected = [], []
for h in folds:
    train = [f for f in folds if f != h]; Wt = stack.fit(used, train)
    P = {f: stack.apply(used, Wt, f) for f in folds}
    Ptr = np.concatenate([P[f] for f in train])
    k = coef(Ptr, np.concatenate([C.truth(f) for f in train]), spatial(Ptr))
    plain.append(score(P[h], C.truth(h))[0]); corrected.append(score(fix(P[h], spatial(P[h]), k), C.truth(h))[0])
use_spatial = np.mean(corrected) > np.mean(plain) + 0.0002 and sum(c > p for c, p in zip(corrected, plain)) >= 2
report.update(spatial={"plain": plain, "corrected": corrected, "used": bool(use_spatial)})
F = stack.apply(used, W, "full")
if use_spatial:
    P = np.concatenate([stack.apply(used, W, f) for f in folds])
    F = fix(F, spatial(F), coef(P, np.concatenate([C.truth(f) for f in folds]), spatial(P)))

test = C.rows("full")[1]
sample = pd.read_csv(find("sample_submission.csv"))
parts = sample["id"].str.split("_", expand=True)
pos = {C.D.stamp[i].strftime("%Y%m%d%H"): k for k, i in enumerate(test)}
ti = parts[0].map(pos).values.astype(int); row, col = parts[1].values.astype(int), parts[2].values.astype(int)
sub = pd.DataFrame({"id": sample["id"]})
for v, n in enumerate(VARS):
    sub[n] = F[ti, row, col, v].astype(np.float64).round(3)
assert list(sub.columns) == list(sample.columns) and len(sub) == 646800 and sub["id"].equals(sample["id"])
assert np.isfinite(sub[VARS].values).all() and sub["RH"].between(0, 100).all() and sub["T"].between(220, 340).all()
assert sub[["U", "V"]].abs().values.max() < 60
out = [p for p in (ROOT / "submissions").glob(f"{tag}*.csv")]
assert not out, f"{tag} already exists; choose another name"
sub.to_csv(ROOT / "submissions" / f"{tag}.csv", index=False)
prev = pd.read_csv(sorted((ROOT / "submissions").glob("sub0[0-9].csv"))[-2])  # an earlier plain file
report["diff_vs_previous"] = float(np.mean([np.sqrt(((sub[v] - prev[v]) ** 2).mean()) / SCALE[i] for i, v in enumerate(VARS)]))
(ROOT / "results" / f"{tag}.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "members"}, separators=(",", ":")))
print({k: v for k, v in sorted(report["members"].items(), key=lambda x: -sum(x[1]))[:12]})
