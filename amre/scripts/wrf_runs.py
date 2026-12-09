"""Is the WRF target produced in daily runs? Look for restarts (jumps between consecutive hours) and for how the
GFS -> WRF mismatch grows with the hour of day. Training data only."""
import json
import numpy as np
import pandas as pd
from common import *

tr, st = load("train"), static()
X, Y, t = tr["X"], tr["Y"], tr["times"]
d = pd.to_datetime(t, format="%Y%m%d%H"); h = hours(t)
I = interp_to_wrf(X, st)
step = np.r_[False, (d[1:] - d[:-1]) == pd.Timedelta("1h")]
idx = np.where(step)[0]


def by_hour(values, where):
    return {int(k): np.round(values[h[where] == k].mean(0), 3).tolist() for k in range(24)}


# hour-to-hour change of the WRF field, and the part not explained by the change of the interpolated GFS
dy = (Y[idx] - Y[idx - 1]); di = I[idx] - I[idx - 1]
jump = np.sqrt((dy ** 2).mean((1, 2))) / SCALE
extra = np.sqrt(((dy - di) ** 2).mean((1, 2))) / SCALE
# spatial roughness of the WRF field (fine-scale structure develops during a simulation)
rough = np.sqrt((np.diff(Y, axis=1) ** 2).mean((1, 2))) / SCALE
res = Y - I
res = res - np.stack([res[h == k].mean(0) for k in range(24)])[h]
spread = np.sqrt((res ** 2).mean((1, 2))) / SCALE
out = {"change_vs_previous_hour [RH,T,U,V]": by_hour(jump, idx), "unexplained_change": by_hour(extra, idx),
       "roughness": by_hour(rough, np.arange(len(t))), "mismatch_spread_vs_gfs": by_hour(spread, np.arange(len(t)))}
(ROOT / "results" / "wrf_runs.json").write_text(json.dumps(out))
for name, v in out.items():
    print(name)
    for k in range(24):
        print(f"  {k:02d}", v[k])
gap = pd.Series(d).diff()
print("segments start hours:", pd.Series(h[(gap != pd.Timedelta('1h')).values]).value_counts().to_dict())
print("segments end hours:", pd.Series(h[(pd.Series(d).diff(-1) != -pd.Timedelta('1h')).values]).value_counts().to_dict())
