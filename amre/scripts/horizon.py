"""Test period starts right after training and runs 5 weeks. Dev folds only look 0-15 days ahead, so here the same
kernels are scored with a 15-day gap (15-30 days ahead). Which ideas keep their advantage? CPU, May/June only."""
import json
import numpy as np
from common import *
import amre_train as A
import ultra_probe as U
import probe3

A.ALL_FOLDS.update({"near_b": ("2024051600", "2024053123"), "near_c": ("2024060100", "2024061523")})
# (train cutoff, evaluation window)
PAIRS = {"gap_b": ("2024050100", ("2024051600", "2024053123")), "gap_c": ("2024051600", ("2024060100", "2024061523"))}
D = U.D
K = probe3.VARIANTS
MEMBERS = {"global_mix": ("U", "A_mix"), "regional43": ("U", "S_grid43"), "beta_extra": ("E", K["c_beta_extra"]),
           "best_rec21": ("E", K["c_beta_extra_rec"]), "best_rec45": ("E", {**K["c_beta_extra_rec"], "base_days": 45}),
           "arccos": ("E", {**K["c_beta_extra_rec"], "kern": "arccos", "lam": 0.6}),
           "beta1_norec": ("E", {**K["c_beta1_extra"], "base_days": 0})}
if "--round2" in __import__("sys").argv:  # push the robust direction further
    R = {**K["c_beta1_extra"], "base_days": 0}
    MEMBERS = {n: ("E", c) for n, c in {
        "beta1_arccos": {**R, "kern": "arccos", "lam": 0.6}, "beta15": {**R, "beta": 1.5}, "beta1_lam24": {**R, "lam": 2.4},
        "beta1_sector32": {**R, "sigma": 0.4, "sectors": [3, 2]}, "beta1_nodecay": {**R, "days": None},
        "beta1_nohour": {**R, "hour_floor": None}, "beta1_amre": {**K["c_am_extra_beta"], "beta": 1.0}}.items()}
OUT = ROOT / "results" / ("horizon2.json" if "--round2" in __import__("sys").argv else "horizon.json")
out = {}
for pair, (cut, (a, b)) in PAIRS.items():
    trn = np.where(D.t < cut)[0]
    val = np.where((D.t >= a) & (D.t <= b))[0]; val = val[D.stamp[val].hour % 3 == 0]
    T = D.Y[val].numpy()
    for name, (kind, cfg) in MEMBERS.items():
        P = U.predict(trn, val, U.CONFIGS.get(cfg) or U.SWEEP[cfg]) if kind == "U" else A.kernel_fit_predict(D, trn, val, cfg).numpy()
        s, r = score(P, T)
        out.setdefault(name, {})[pair] = s
        print(pair, name, round(s, 4), r, flush=True)
        OUT.write_text(json.dumps(out, indent=1))
for n, d in out.items():
    print(n, {k: round(v, 4) for k, v in d.items()}, "mean", round(float(np.mean(list(d.values()))), 4))
