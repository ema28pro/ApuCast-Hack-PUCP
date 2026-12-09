"""Other structural patterns? (1) GFS: forecast-cycle splices or temporal interpolation by hour. (2) WRF: restart at other
hours, repeated or frozen values, exact relations. Training and test inputs only."""
import json
import numpy as np
import pandas as pd
from common import *

tr, te, st = load("train"), load("test"), static()
out = {}
for tag, d_ in (("train", tr), ("test", te)):
    X, t = d_["X"], d_["times"]
    d = pd.to_datetime(t, format="%Y%m%d%H"); h = hours(t); sd = X.reshape(-1, 4).std(0)
    one = np.r_[False, (d[1:] - d[:-1]) == pd.Timedelta("1h")]
    two = np.r_[False, one[1:-1] & one[2:], False]
    i1 = np.where(one)[0]; i2 = np.where(two)[0]
    jump = np.sqrt((((X[i1] - X[i1 - 1]) / sd) ** 2).mean((1, 2)))
    curv = np.sqrt((((X[i2 + 1] - 2 * X[i2] + X[i2 - 1]) / sd) ** 2).mean((1, 2)))   # ~0 where linearly interpolated
    out[f"gfs_jump_{tag}"] = {k: np.round(jump[h[i1] == k].mean(0), 3).tolist() for k in range(24)}
    out[f"gfs_curvature_{tag}"] = {k: np.round(curv[h[i2] == k].mean(0), 4).tolist() for k in range(24)}
    out[f"gfs_integer_share_{tag}"] = [round(float(np.mean(np.abs(X[..., v] - np.round(X[..., v])) < 1e-4)), 3) for v in range(4)]
Y, t = tr["Y"], tr["times"]; h = hours(t)
out["wrf_clip_share"] = {"RH0": float((Y[..., 0] <= 0.01).mean()), "RH100": float((Y[..., 0] >= 99.99).mean())}
out["wrf_unique_per_field_00_vs_12"] = [[int(np.median([len(np.unique(Y[i, ..., v])) for i in np.where(h == k)[0][:30]])) for v in range(4)] for k in (0, 12)]
(ROOT / "results" / "structure.json").write_text(json.dumps(out))
for k in ("gfs_jump_train", "gfs_curvature_train", "gfs_jump_test", "gfs_curvature_test"):
    print(k)
    for hh in range(24):
        print(f"  {hh:02d}", out[k][hh])
print({k: v for k, v in out.items() if not k.startswith(("gfs_jump", "gfs_curv"))})
