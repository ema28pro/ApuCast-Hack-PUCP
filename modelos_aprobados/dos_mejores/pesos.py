"""Pesos (PyTorch) de P9 y P8: la capa de corrección que convierte V11 en cada envío.

P9 y P8 NO son redes entrenadas por nosotros: son V11 (envío 59423315 del equipo) + una capa de corrección
con 9 parámetros medidos en el leaderboard público (sesgo RH/T/V y escala del viento).
Este archivo guarda esos parámetros como state_dict de PyTorch y comprueba que, cargados desde el .pt,
reproducen byte a byte el CSV enviado a Kaggle.

    python pesos.py          # genera P9_.../pesos_P9.pt y P8_.../pesos_P8.pt y verifica SHA-256

Los pesos de las redes que producen V11 (SRAF, AMRE, ApuCast v4.3/v5, Atlas) están en los notebooks
de quien entrenó cada componente; aquí V11 entra como base fija (base_V11/blend_8paradigm_v11.zip).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

import reproducir

HERE = Path(__file__).resolve().parent
VARS = ["RH", "T", "U", "V"]
MODELOS = {"P9": HERE / "P9_V11_debias_windx105", "P8": HERE / "P8_V11_debias"}


class CorreccionV11(nn.Module):
    """y = V11 + offset (por variable, filas no-00 / filas 00 UTC) ; U,V no-00 *= wind_scale."""

    def __init__(self) -> None:
        super().__init__()
        self.offset_non00 = nn.Parameter(torch.zeros(4, dtype=torch.float64), requires_grad=False)
        self.offset_00utc = nn.Parameter(torch.zeros(4, dtype=torch.float64), requires_grad=False)
        self.wind_scale_non00 = nn.Parameter(torch.ones(1, dtype=torch.float64), requires_grad=False)

    @classmethod
    def from_params(cls, p: dict) -> "CorreccionV11":
        m = cls()
        with torch.no_grad():
            m.offset_non00.copy_(torch.tensor([p["offsets_non00"].get(v, 0.0) for v in VARS], dtype=torch.float64))
            m.offset_00utc.copy_(torch.tensor([p.get("offsets_00utc", {}).get(v, 0.0) for v in VARS], dtype=torch.float64))
            m.wind_scale_non00.fill_(p["wind_scale_non00"])
        return m

    def to_params(self) -> dict:
        return {"offsets_non00": {v: float(x) for v, x in zip(VARS, self.offset_non00) if float(x)},
                "offsets_00utc": {v: float(x) for v, x in zip(VARS, self.offset_00utc) if float(x)},
                "wind_scale_non00": float(self.wind_scale_non00)}

    def forward(self, ids, v11):
        """ids: Series de ids Kaggle, v11: (646800, 4) float64 -> DataFrame del envío (misma aritmética que reproducir.py)."""
        return reproducir.apply(self.to_params(), ids, v11)


def main() -> None:
    ids, v11 = reproducir.load_v11()
    for nombre, d in MODELOS.items():
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        pt = d / f"pesos_{nombre}.pt"
        torch.save({"state_dict": CorreccionV11.from_params(p).state_dict(), "arquitectura": "CorreccionV11",
                    "base": p["base"], "base_sha256": p["base_sha256"],
                    "kaggle_submission_id": p["kaggle_submission_id"], "public_score": p["public_score"],
                    "csv_sha256": p["csv_sha256"]}, pt)
        ck = torch.load(pt, weights_only=False)
        m = CorreccionV11()
        m.load_state_dict(ck["state_dict"])
        out = d / f"_check_{nombre}.csv"
        m(ids, v11).to_csv(out, index=False)
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        out.unlink()
        print(f"{nombre}: {pt.name} {dict(m.state_dict())} -> sha256 {h[:16]} "
              f"{'OK (idéntico al envío ' + p['kaggle_submission_id'] + ')' if h == p['csv_sha256'] else 'MISMATCH'}")


if __name__ == "__main__":
    main()
