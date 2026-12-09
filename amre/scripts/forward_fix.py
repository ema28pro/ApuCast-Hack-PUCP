"""Forward-only correction of the ensemble: regress the blend residual on blend anomaly and local GFS anomaly (and a
smooth per-pixel bias) using only EARLIER periods, then apply to the next one. Does it help every time?"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from common import *
import amre_train as A
import combine_lib as C
import stack

D = C.D
order = ["may_a", "may_b", "jun_a"]
names = json.loads((ROOT / "results" / "sub07.json").read_text())["members"]
names = [n for n in names if all((n, f) in C.OOF or (C.CACHE / f"{n}__{f}.npy").exists() for f in order)]
I = interp_to_wrf(D.X[:D.n].numpy(), D.static_np)
blend, feats, res_ = {}, {}, {}
for held in order:
    W = stack.fit(names, [f for f in order if f != held]); P = stack.apply(names, W, held)
    trn, rows = C.rows(held)
    clim = A.climatology(D, trn, 0).numpy()[D.hour[rows].numpy()]
    ic = np.stack([I[trn[D.hour.numpy()[trn] == h]].mean(0) for h in range(24)])[D.hour.numpy()[rows]]
    blend[held] = P; feats[held] = (P - clim, I[rows] - ic); res_[held] = C.truth(held) - P
out = {}
for target, past in [("may_b", ["may_a"]), ("jun_a", ["may_a", "may_b"])]:
    base = score(blend[target], C.truth(target))[0]
    for kind in ("slopes", "bias", "both"):
        Q = blend[target].copy()
        for strength in (0.5,):
            rest = {f: res_[f].copy() for f in past}
            for v in range(4):
                if kind in ("slopes", "both"):
                    M = np.concatenate([np.stack([np.ones_like(feats[f][0][..., v]), feats[f][0][..., v], feats[f][1][..., v]], -1).reshape(-1, 3) for f in past]).astype(np.float64)
                    r = np.concatenate([res_[f][..., v].ravel() for f in past]).astype(np.float64)
                    G = M.T @ M; coef = np.linalg.solve(G + 0.05 * np.diag(np.diag(G)), M.T @ r)
                    X = np.stack([np.ones_like(feats[target][0][..., v]), feats[target][0][..., v], feats[target][1][..., v]], -1)
                    Q[..., v] += strength * (X @ coef).astype(np.float32)
                if kind in ("bias", "both"):
                    maps = np.concatenate([res_[f][..., v] for f in past]).mean(0)
                    Q[..., v] += strength * 0.6 * gaussian_filter(maps, 2.0)
        Q[..., 0] = Q[..., 0].clip(0, 100)
        s = score(Q, C.truth(target))[0]
        out[f"{target}_{kind}"] = [base, s]
        print(target, kind, "base", round(base, 5), "corrected", round(s, 5), "diff", round(s - base, 5), flush=True)
(ROOT / "results" / "forward_fix.json").write_text(json.dumps(out))
