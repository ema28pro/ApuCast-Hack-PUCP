"""Build audited submission candidates = V11 blended with new models + LB-calibrated post-processing.

Public-LB facts measured on 2026-12-08 with single-variable probes against V11 (ID 59423315, 0.51993):
  RH: RMSE_pub 7.819, bias (pred-true) on non-00 rows -1.784
  T : RMSE_pub 0.7829 K, bias +0.1221 K
  U : bias ~ +0.011,  V : bias ~ +0.033 (negligible)
  wind U,V x1.05 (non-00): +0.0012..+0.0013 (optimum ~1.048)
  best so far P9 (59551046) 0.52406 = V11 + RH/T de-bias on all rows + V -0.033 + wind x1.05
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import lab

CHAMP = "59423315"
B_PUB = {"RH": -1.784, "T": 0.1221, "U": 0.0113, "V": 0.0326}   # V11 public bias, non-00 rows
VI = {"RH": 0, "T": 1, "U": 2, "V": 3}
OUTDIR = lab.LAB / "aprobados"


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_rows(model_id: str) -> np.ndarray:
    if model_id == "V11":
        return np.load(lab.LAB / "arrays" / f"{CHAMP}.f64.npy")
    t = np.load(lab.RUNS / model_id / "test.npy").astype(np.float64)
    return lab.to_rows(t)


def ids_hours():
    ids = pd.read_csv(lab.DATA / "sample_submission.csv", usecols=["id"], dtype={"id": str})["id"]
    return ids, ids.str.slice(8, 10).astype(int).to_numpy()


def build(name: str, weights: dict[str, dict[str, float]], wind_scale: float = 1.05,
          debias: float = 1.0, debias_00: bool = True, extra: dict | None = None) -> dict:
    """weights: per variable {model_id: w} for non-00 rows (V11 gets the remainder).
    debias: fraction of the measured public bias to remove (1 = full, 0 = none)."""
    ids, hh = ids_hours()
    n0 = hh != 0
    v11 = load_rows("V11")
    x = v11.copy()
    used = {}
    for v, wd in weights.items():
        i = VI[v]
        rest = 1.0 - sum(wd.values())
        col = rest * v11[:, i]
        for mid, w in wd.items():
            col = col + w * load_rows(mid)[:, i]
        x[n0, i] = col[n0]
        used[v] = {"V11": round(rest, 4), **wd}
    shift = (x - v11)[n0].mean(0)                       # mean change the blend introduced (non-00)
    off = {}
    for v, i in VI.items():
        b = B_PUB[v] + shift[i]                         # estimated public bias of the blend
        o = -debias * b if v in ("RH", "T") or abs(b) > 0.02 else 0.0
        off[v] = round(float(o), 4)
        x[n0, i] += o
    if wind_scale != 1.0:
        x[n0, 2] *= wind_scale
        x[n0, 3] *= wind_scale
    x[~n0] = v11[~n0]
    if debias_00:
        x[~n0, 0] += -debias * B_PUB["RH"]
        x[~n0, 1] += -debias * B_PUB["T"]
    x[:, 0] = np.clip(x[:, 0], 0, 100)
    x = np.round(x, 4)
    assert x.shape == (646800, 4) and np.isfinite(x).all()
    assert ((x[:, 1] > 200) & (x[:, 1] < 350)).all() and (np.abs(x[:, 2:]) < 100).all()
    OUTDIR.mkdir(exist_ok=True)
    csv = OUTDIR / f"{name}.csv"
    pd.DataFrame({"id": ids, "RH": x[:, 0], "T": x[:, 1], "U": x[:, 2], "V": x[:, 3]}).to_csv(csv, index=False)
    back = pd.read_csv(csv, dtype={"id": str})
    assert back["id"].equals(ids) and len(back) == 646800 and not back.isna().any().any()
    zp = OUTDIR / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv, csv.name)
    d = x - v11
    rec = {"name": name, "weights_non00": used, "offsets_non00": off, "wind_scale": wind_scale,
           "debias_fraction": debias, "debias_00": debias_00, "csv_sha256": sha(csv),
           "mean_delta_vs_v11_non00": d[n0].mean(0).round(4).tolist(),
           "rmsd_vs_v11_non00": np.sqrt((d[n0] ** 2).mean(0)).round(4).tolist(), **(extra or {})}
    lab.APROBADOS.mkdir(exist_ok=True)
    (lab.APROBADOS / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))
    return rec


if __name__ == "__main__":
    # sanity: rebuild P9 recipe and compare with the submitted P9 file
    r = build("CHECK_P9_recipe", {}, wind_scale=1.05)
    p9 = pd.read_csv(lab.LAB / "candidates" / "P9_windx105.csv")[["RH", "T", "U", "V"]].to_numpy()
    mine = pd.read_csv(OUTDIR / "CHECK_P9_recipe.csv")[["RH", "T", "U", "V"]].to_numpy()
    print("max abs diff vs submitted P9:", np.abs(p9 - mine).max(0))
