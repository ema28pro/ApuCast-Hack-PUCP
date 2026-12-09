"""Strengthen the low-correlation EOF-MLP family: same idea that helped the kernels (target relative to climatology plus
a share of the local GFS anomaly), more output modes, terrain-free but diverse. Dev folds only."""
import json, time
import numpy as np
import torch
from common import *
import amre_train as A
import combine_lib as C
import eof_family as E
import stack

D = C.D; X, Y, hour = E.X, E.Y, E.hour
I = torch.nn.functional.grid_sample(D.X.permute(0, 3, 1, 2), D.grid.expand(len(D.X), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()
S = SCALE.astype(np.float32)


def run(trn, rows, beta, rank, k, recent):
    Ftr, Fva = E.design(trn, rows, k=k)
    base_rows = trn[D.stamp[trn] > D.stamp[trn].max() - np.timedelta64(recent, "D")] if recent else trn
    clim = np.stack([Y[base_rows[hour[base_rows] == h]].mean(0) for h in range(24)])
    ic = np.stack([I[trn[hour[trn] == h]].mean(0) for h in range(24)])
    base = lambda i: clim[hour[i]] + beta * (I[i] - ic[hour[i]])
    R = torch.from_numpy(((Y[trn] - base(trn)) / S).reshape(len(trn), -1)); m = R.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(R - m, q=rank, center=False, niter=4)
    P = E.mlps(Ftr, ((R - m) @ V).numpy(), Fva)
    out = (P @ V.numpy().T + m.numpy()).reshape(-1, 70, 35, 4) * S + base(rows)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out.astype(np.float32)


VARIANTS = {"eofm_shift": dict(beta=0.6, rank=150, k=120, recent=21), "eofm_wide": dict(beta=1.0, rank=300, k=250, recent=0)}
folds = list(A.DEV_FOLDS)
names = [x for x in C.available(folds) if (x, "full") in C.OOF]
strength = {x: np.mean([score(C.get(x, f), C.truth(f))[0] for f in folds]) for x in names}
top = sorted(names, key=strength.get, reverse=True)[:30]
ref = stack.lofo(top)["mean"]
res = {}
for name, cfg in VARIANTS.items():
    s = []
    for f in folds:
        t0 = time.time(); P = run(*C.rows(f), **cfg)
        np.save(C.CACHE / f"{name}__{f}.npy", P); s.append(score(P, C.truth(f))[0])
        print(f, name, round(s[-1], 4), f"{time.time() - t0:.0f}s", flush=True)
    res[name] = {"single": s, "gain": stack.lofo(top + [name])["mean"] - ref}
    print(name, "mean", round(float(np.mean(s)), 4), "gain", round(res[name]["gain"], 5), "(eof_mlp .443, gain .00067)", flush=True)
    (ROOT / "results" / "eof_mlp2.json").write_text(json.dumps(res, indent=1))
family = ["eof_analog", "eof_mlp", *VARIANTS]
res["family_gain"] = stack.lofo(top + family)["mean"] - ref
print("whole low-correlation family gain", round(res["family_gain"], 5), flush=True)
(ROOT / "results" / "eof_mlp2.json").write_text(json.dumps(res, indent=1))
