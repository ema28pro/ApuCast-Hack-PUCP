"""Validate the downloaded team submission (data only), measure how different it is from sub07 and write candidate
blends with a FIXED weight chosen in advance. Not validated offline: there are no historical Atlas predictions.
Usage: python blend_atlas.py [weight_of_atlas]"""
import io, sys, zipfile
import numpy as np
import pandas as pd
from common import *

raw = (ROOT / "external" / "atlas" / "59019876.raw").read_bytes()
if raw[:2] == b"PK":
    z = zipfile.ZipFile(io.BytesIO(raw)); names = z.namelist(); assert len(names) == 1 and names[0].endswith(".csv"), names
    raw = z.read(names[0])
atlas = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
base = sys.argv[2] if len(sys.argv) > 2 else "sub07"
ours = pd.read_csv(ROOT / "submissions" / f"{base}.csv", dtype={"id": str})
assert list(atlas.columns) == ["id", *VARS] and len(atlas) == 646800 and atlas["id"].is_unique
atlas = atlas.set_index("id").loc[ours["id"]].reset_index()
A, B = atlas[VARS].values.astype(np.float64), ours[VARS].values.astype(np.float64)
assert np.isfinite(A).all() and (A[:, 0] >= 0).all() and (A[:, 0] <= 100).all() and (A[:, 1] > 220).all() and (A[:, 1] < 340).all()
hour = ours["id"].str[8:10].values
diff = np.sqrt(((A - B) ** 2).mean(0)) / SCALE
diff0 = np.sqrt(((A[hour == "00"] - B[hour == "00"]) ** 2).mean(0)) / SCALE
print("format ok | RMS difference / scale:", dict(zip(VARS, diff.round(3))), "| at 00 UTC:", dict(zip(VARS, diff0.round(3))))
w = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
M = (1 - w) * B + w * A
M[hour == "00"] = B[hour == "00"]  # keep our dedicated 00 UTC model
out = ours.copy(); out[VARS] = np.round(M, 3)
target = ROOT / "submissions" / f"cand_{base}_atlas{int(round(w * 100))}.csv"
out.to_csv(target, index=False)
assert np.isfinite(out[VARS].values).all() and out["RH"].between(0, 100).all()
print("written", target.name)
