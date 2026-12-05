"""Mezcla auditada entre dos o más submissions del equipo (p. ej. SRAF36 + v4.3/v4.4).

Uso rápido (85% SRAF36 + 15% v4.3):
  python train/blend_team.py ^
    --base SRAF36_ComplementaryWind.csv ^
    --cand v4_3_fluid_wind_00utc_tta.csv ^
    --w-rh 0.15 --w-t 0.15 --w-u 0.20 --w-v 0.20 ^
    --out team_blend_sraf36_v43.csv

Si se pasa --freeze-00utc, conserva intacta la hora 00 UTC del archivo --base.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

VARS = ("RH", "T", "U", "V")


def main() -> None:
    p = argparse.ArgumentParser(description="Mezcla verificada de submissions por variable")
    p.add_argument("--base", type=Path, required=True, help="CSV base de mayor score (p. ej. SRAF36 0.51237)")
    p.add_argument("--cand", type=Path, required=True, help="CSV candidato diverso (p. ej. v4.3 o v4.4)")
    p.add_argument("--w-rh", type=float, default=0.15, help="Peso del candidato en RH (0..1)")
    p.add_argument("--w-t", type=float, default=0.15, help="Peso del candidato en T (0..1)")
    p.add_argument("--w-u", type=float, default=0.20, help="Peso del candidato en U (0..1)")
    p.add_argument("--w-v", type=float, default=0.20, help="Peso del candidato en V (0..1)")
    p.add_argument("--freeze-00utc", action="store_true", help="Mantiene 100% --base en las filas 00 UTC")
    p.add_argument("--out", type=Path, required=True, help="Ruta del CSV mezclado de salida")
    args = p.parse_args()

    df_b = pd.read_csv(args.base)
    df_c = pd.read_csv(args.cand)

    assert len(df_b) == len(df_c), f"Distinto número de filas: {len(df_b)} vs {len(df_c)}"
    assert (df_b["id"].values == df_c["id"].values).all(), "Los IDs o su orden no coinciden!"

    weights = {"RH": args.w_rh, "T": args.w_t, "U": args.w_u, "V": args.w_v}
    out = pd.DataFrame({"id": df_b["id"]})
    is_00 = df_b["id"].str.slice(8, 10).values == "00"

    for v in VARS:
        w = float(weights[v])
        assert 0.0 <= w <= 1.0, f"Peso inválido para {v}: {w}"
        vb = df_b[v].values.astype(np.float64)
        vc = df_c[v].values.astype(np.float64)
        corr = float(np.corrcoef(vb, vc)[0, 1])
        rmse_diff = float(np.sqrt(np.mean((vb - vc) ** 2)))
        blended = (1.0 - w) * vb + w * vc
        if args.freeze_00utc:
            blended = np.where(is_00, vb, blended)
        if v == "RH":
            blended = np.clip(blended, 0.0, 100.0)
        out[v] = np.round(blended, 3)
        print(f"  {v}: w_cand={w:.2f} | corr={corr:.5f} | RMSD(base,cand)={rmse_diff:.4f}")

    assert not out.isna().any().any(), "Se detectaron NaN en la mezcla!"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"\nMezcla guardada: {args.out} ({len(out)} filas, SHA-256={sha[:16]}...)")


if __name__ == "__main__":
    main()
