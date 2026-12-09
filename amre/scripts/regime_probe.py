"""Does removing the restart regime (00-02 UTC) from training sharpen the other hours? Dev folds, scored without 00."""
import json, time
import numpy as np
from common import *
import amre_train as A
import combine_lib as C

B = A.CFG["kernels"]["rk_grid43"]
BEST = {**B, "beta": 0.6, "extra": True, "base_days": 21}
VAR = {"g_drop0": {**BEST, "hour_penalty": [[0, 1e9]]},
       "g_drop012": {**BEST, "hour_penalty": [[0, 1e9], [1, 1e9], [2, 1e9]]},
       "g_soft": {**BEST, "hour_penalty": [[0, 1e9], [1, 4.0], [2, 2.0]]}}
folds = list(A.DEV_FOLDS)
out = {}


def no00(P, f):
    T = C.truth(f); m = C.D.stamp[C.rows(f)[1]].hour.values != 0
    r = rmse(P[m], T[m]); return float(1 - (r / SCALE).mean()), r / SCALE


ref = [no00(C.get("k_best", f), f) for f in folds]
print("reference k_best (without 00):", np.round([r[0] for r in ref], 4), flush=True)
for name, cfg in VAR.items():
    s = []; t0 = time.time()
    for f in folds:
        file = C.CACHE / f"{name}__{f}.npy"
        if not file.exists():
            np.save(file, A.kernel_fit_predict(C.D, *C.rows(f), cfg).numpy())
        s.append(no00(np.load(file), f))
    diff = [a[0] - b[0] for a, b in zip(s, ref)]
    out[name] = {"scores": [a[0] for a in s], "diff": diff}
    print(name, np.round([a[0] for a in s], 4), "vs ref", np.round(diff, 4), f"{time.time() - t0:.0f}s", flush=True)
    (ROOT / "results" / "regime_probe.json").write_text(json.dumps(out, indent=1))
