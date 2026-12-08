"""Reproduce ShadowBytes submissions P9, P8 (and the hedge P10) byte-for-byte from the V11 base.

    python reproducir.py            # writes P9 and P10 CSVs next to this file and checks SHA-256

Requires: numpy, pandas. Input: base_V11/blend_8paradigm_v11.zip (Kaggle submission 59423315).
Post-processing only touches the rows/variables described in each params.json.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VARS = ["RH", "T", "U", "V"]


def load_v11() -> tuple[pd.Series, np.ndarray]:
    with zipfile.ZipFile(HERE / "base_V11" / "blend_8paradigm_v11.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            df = pd.read_csv(f, dtype={"id": str})
    return df["id"], df[VARS].to_numpy(np.float64)


def apply(params: dict, ids: pd.Series, v11: np.ndarray) -> pd.DataFrame:
    hh = ids.str.slice(8, 10).astype(int).to_numpy()
    not00 = hh != 0
    x = v11.copy()
    off = params["offsets_non00"]
    scale = round(params["wind_scale_non00"] - 1.0, 10)  # exactly 0.05 as used when the files were built
    for vi, v in enumerate(VARS):
        add = np.zeros(len(x))
        add[not00] += off.get(v, 0.0)
        if v in ("U", "V") and scale:
            add += scale * v11[:, vi] * not00     # wind amplitude: U,V -> U,V * scale (non-00 rows)
        x[:, vi] = x[:, vi] + add
    x[:, 0] = np.clip(x[:, 0], 0.0, 100.0)
    x = np.round(x, 4)
    x[~not00] = v11[~not00]                       # 00 UTC rows start from V11
    for vi, v in enumerate(VARS):
        if v in params.get("offsets_00utc", {}):
            x[~not00, vi] = np.round(v11[~not00, vi] + params["offsets_00utc"][v], 4)
    x[:, 0] = np.clip(x[:, 0], 0.0, 100.0)
    return pd.DataFrame({"id": ids, **{v: x[:, i] for i, v in enumerate(VARS)}})


def main() -> None:
    ids, v11 = load_v11()
    for d in sorted(p.parent for p in HERE.parent.rglob("params.json")):  # dos_mejores/* and ../cobertura_P10
        params = json.loads((d / "params.json").read_text(encoding="utf-8"))
        out = HERE / f"{params['file_name']}"
        apply(params, ids, v11).to_csv(out, index=False)
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        ok = h == params["csv_sha256"]
        print(f"{d.name}: {out.name} sha256={h[:16]}... {'OK (identical to submitted file)' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
