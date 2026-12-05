"""Mezcla N submissions del equipo con pesos por variable (extensión de blend_team.py).

Uso típico (mismo esquema de tu blend 3-way 0.51612, ahora con N componentes):

    python train/blend_nway.py ^
        --files SRAF36_ComplementaryWind.csv v4_3_fluid_wind_00utc_tta.csv v5_daily_trajectory_24h.csv ^
        --w-rh 0.74,0.14,0.12 --w-t 0.78,0.11,0.11 --w-u 0.68,0.17,0.15 --w-v 0.68,0.17,0.15 ^
        --freeze-00utc --freeze-vars RH,T,U,V ^
        --out blend_4way.csv

- El primer archivo es la base (lo que se congela en 00 UTC si usas --freeze-00utc).
- Pesos por variable como listas separadas por coma; se normalizan para sumar 1.
- Imprime correlación y RMSD entre componentes para auditar diversidad.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

VARS = ("RH", "T", "U", "V")


def parse_weights(s: str, n: int, name: str) -> np.ndarray:
    w = np.array([float(x) for x in s.split(",")], dtype=np.float64)
    if len(w) != n:
        raise SystemExit(f"--{name} espera {n} pesos (uno por archivo), recibió {len(w)}")
    if (w < 0).any() or w.sum() <= 0:
        raise SystemExit(f"--{name} con pesos inválidos: {w}")
    return w / w.sum()


def main() -> None:
    p = argparse.ArgumentParser(description="Mezcla N submissions por variable")
    p.add_argument("--files", nargs="+", required=True, help="CSVs a mezclar (el primero es la base)")
    p.add_argument("--w-rh", required=True)
    p.add_argument("--w-t", required=True)
    p.add_argument("--w-u", required=True)
    p.add_argument("--w-v", required=True)
    p.add_argument("--freeze-00utc", action="store_true", help="Mantiene la base intacta en filas 00 UTC")
    p.add_argument("--freeze-vars", default="RH,T,U,V", help="Variables a congelar en 00 UTC (default todas)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    dfs = [pd.read_csv(f) for f in args.files]
    n = len(dfs)
    names = [Path(f).stem for f in args.files]
    assert n >= 2, "Se necesitan al menos 2 archivos"
    for df in dfs[1:]:
        assert len(df) == len(dfs[0]), "Distinto número de filas entre archivos"
        assert (df["id"].values == dfs[0]["id"].values).all(), "IDs u orden no coinciden"

    weights = {
        "RH": parse_weights(args.w_rh, n, "w-rh"),
        "T": parse_weights(args.w_t, n, "w-t"),
        "U": parse_weights(args.w_u, n, "w-u"),
        "V": parse_weights(args.w_v, n, "w-v"),
    }

    out = pd.DataFrame({"id": dfs[0]["id"]})
    is_00 = dfs[0]["id"].str.slice(8, 10).values == "00"
    freeze_vars = set(args.freeze_vars.split(","))

    for v in VARS:
        cols = np.stack([df[v].values.astype(np.float64) for df in dfs], axis=1)  # (R, N)
        w = weights[v]
        # diagnóstico de diversidad
        corrs = [float(np.corrcoef(cols[:, 0], cols[:, i])[0, 1]) for i in range(1, n)]
        rmsds = [float(np.sqrt(np.mean((cols[:, 0] - cols[:, i]) ** 2))) for i in range(1, n)]
        blended = cols @ w
        if args.freeze_00utc and v in freeze_vars:
            blended = np.where(is_00, cols[:, 0], blended)
        if v == "RH":
            blended = np.clip(blended, 0.0, 100.0)
        out[v] = np.round(blended, 3)
        print(f"  {v}: pesos={np.round(w, 4).tolist()} | corr base vs resto={np.round(corrs, 4).tolist()} | RMSD={np.round(rmsds, 4).tolist()}")

    assert not out.isna().any().any(), "NaNs detectados en la mezcla!"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"\nMezcla {n}-way guardada: {args.out} ({len(out)} filas, SHA-256={sha[:16]}...)")


if __name__ == "__main__":
    main()
