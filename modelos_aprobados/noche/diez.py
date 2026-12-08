"""Los 10 candidatos fijos para subir a mano (sin pasos intermedios).

    python diez.py     # construye candidatos_diez/Dnn_*/ (zip + params.json + pesos_Dnn.pt), tabla y verificación

Cada candidato = P9 + mezcla del UNet propio en U, V, T (filas no-00 UTC), opcionalmente RH con el envío
del equipo 59423568. Se exige que el score esperado supere a P9 (0.52406) incluso en el escenario
pesimista del UNet; si alguno no lo cumple, el script falla y no lo construye.
"""
from __future__ import annotations

import json

import numpy as np

import noche as N

N.OUT = N.KIT / "candidatos_diez"
RH_EXTRA = "59423568"
DIEZ = [  # nombre, pesos UNet por variable, peso del envío 59423568 en RH
    ("D01_seguro", {"U": .18, "V": .16, "T": .17}, 0.0),
    ("D02", {"U": .22, "V": .20, "T": .20}, 0.0),
    ("D03", {"U": .25, "V": .22, "T": .22}, 0.0),
    ("D04", {"U": .28, "V": .26, "T": .24}, 0.0),
    ("D05", {"U": .30, "V": .28, "T": .25}, 0.0),
    ("D06_RH", {"U": .18, "V": .16, "T": .17}, 0.2),
    ("D07_RH", {"U": .22, "V": .20, "T": .20}, 0.2),
    ("D08_RH", {"U": .25, "V": .22, "T": .22}, 0.2),
    ("D09_RH", {"U": .28, "V": .26, "T": .24}, 0.2),
    ("D10_RH", {"U": .30, "V": .28, "T": .25}, 0.2),
]


def main() -> None:
    ids, n0, X, comps = N.load()
    names = ["UNet", RH_EXTRA]
    D = N.dmat(n0, X, comps, names)
    sk = N.PRIOR["public_skill_range"]
    rx = 1.02 * N.PRIOR["extras"][RH_EXTRA]["B_n0"][0]          # 2 % safety margin on the team model
    rows = []
    for name, al, brh in DIEZ:
        W = {v: np.array([1 - a, a, 0.0]) for v, a in al.items()}
        if brh:
            W["RH"] = np.array([1 - brh, 0.0, brh])
        exp = {}
        for lab, s in zip(("pesimista", "central", "optimista"), sk):
            bu = N.b_unet_prior(s)
            B = {v: np.array([bu[N.VARS.index(v)], rx]) for v in W}
            exp[lab] = round(N.score_of(W, B, D), 5)
        assert exp["pesimista"] > N.P9_SCORE, f"{name} does not beat P9 in the pessimistic case"
        rec = N.build(name, W, names, ids, n0, X, comps,
                      {"expected_public_score": exp, "beats_P9_0.52406": "en los 3 escenarios",
                       "unet_public_skill_scenarios": dict(zip(("pesimista", "central", "optimista"), sk))})
        rows.append((name, al, brh, exp, rec["csv_sha256"]))
    print("| # | U | V | T | RH (59423568) | pesimista | central | optimista | sha256 |")
    for name, al, brh, e, h in rows:
        print(f"| {name} | {al['U']:.2f} | {al['V']:.2f} | {al['T']:.2f} | {brh:.2f} | {e['pesimista']:.5f} | "
              f"{e['central']:.5f} | {e['optimista']:.5f} | `{h[:12]}` |")
    N.verificar()
    (N.OUT / "tabla.json").write_text(json.dumps([{"name": r[0], "unet": r[1], "rh_59423568": r[2],
                                                   "expected": r[3], "csv_sha256": r[4]} for r in rows],
                                                 indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
