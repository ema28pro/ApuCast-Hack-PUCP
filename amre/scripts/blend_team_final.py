"""Final candidates: the team's best file (data only) blended with sub07. sub07 first gets the same calibration the team
applies (so the blend does not dilute it); 00 UTC rows stay exactly as the team's file. Writes, never submits."""
import io, sys, zipfile
import numpy as np
import pandas as pd
from common import *


def read(path):
    raw = path.read_bytes()
    for _ in range(2):  # the download may wrap the submitted zip
        if raw[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(raw)); names = z.namelist(); assert len(names) == 1, names
            raw = z.read(names[0])
    return pd.read_csv(io.BytesIO(raw), dtype={"id": str})


files = [f for f in (ROOT / "external" / "team_d01").iterdir() if f.is_file()]
assert len(files) == 1, files
team = read(files[0])
ours = pd.read_csv(ROOT / "submissions" / "sub07.csv", dtype={"id": str})
assert list(team.columns) == ["id", *VARS] and len(team) == 646800 and team["id"].is_unique
team = team.set_index("id").loc[ours["id"]].reset_index()
T, A = team[VARS].values.astype(np.float64), ours[VARS].values.astype(np.float64)
assert np.isfinite(T).all() and (T[:, 0] >= 0).all() and (T[:, 0] <= 100).all() and (T[:, 1] > 220).all()
rest = (ours["id"].str[8:10] != "00").values
C = A.copy()
C[rest, 0] += 1.784; C[rest, 1] -= 0.122; C[rest, 3] -= 0.033; C[rest, 2:] *= 1.05
C[:, 0] = C[:, 0].clip(0, 100)
d = np.sqrt(((T[rest] - C[rest]) ** 2).mean(0)) / SCALE
print("difference team vs ours (RMS/scale, non-00):", dict(zip(VARS, d.round(4).tolist())))
print("mean team - ours:", dict(zip(VARS, (T[rest] - C[rest]).mean(0).round(3).tolist())))
for w in (0.1, 0.18):
    M = T.copy(); M[rest] = (1 - w) * T[rest] + w * C[rest]
    out = ours[["id"]].copy()
    for i, v in enumerate(VARS):
        out[v] = np.round(M[:, i], 3)
    out["RH"] = out["RH"].clip(0, 100)
    assert len(out) == 646800 and np.isfinite(out[VARS].values).all()
    target = ROOT / "submissions" / f"final_D01_amre{int(w * 100)}.csv"
    out.to_csv(target, index=False)
    print("written", target.name)
