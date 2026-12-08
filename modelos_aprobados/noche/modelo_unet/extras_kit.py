"""Round-2 components for the night kit: full team models with known public score, one block of variables each.

Their per-variable public error is not measured, so it uses the profile prior validated on the team's blends:
V11's per-variable public RMSE scaled by (1 - score) / (1 - 0.51993), minus the model's own public bias
(V11's measured bias + the model's mean difference to V11). Writes extra_<ref>_rows.npy and updates prior.json.
"""
from __future__ import annotations

import json

import numpy as np

import aprobar
import lab

EXTRAS = {   # ref: (variables it may change, public score, description)
    "59423568": (["RH"], 0.50022, "team submission 2026-12-07 (no description), best RH diversity vs P9"),
    "59370894": (["T"], 0.50201, "ApuCast v4.3 (5 families + 00 UTC specialist)"),
    "59182516": (["U", "V"], 0.50933, "AMRE sub07 (sector EOF-MLP members + 00 UTC model)"),
}
V11_RAW = np.array([7.8192, 0.7829, 1.4898, 1.4121])      # V11 public RMSE incl. bias (U/V split 1.055)
B_V11 = np.array([aprobar.B_PUB[v] for v in lab.VARS])
K = 1.0626


def main():
    kit = lab.APROBADOS / "noche"
    prior = json.loads((kit / "prior.json").read_text(encoding="utf-8"))
    _, hh = aprobar.ids_hours()
    n0 = hh != 0
    v11 = aprobar.load_rows("V11")
    out = {}
    for ref, (vs, sc, desc) in EXTRAS.items():
        S = np.load(lab.LAB / "arrays" / f"{ref}.f64.npy")
        raw = V11_RAW * (1 - sc) / (1 - 0.51993)
        b = B_V11 + (S[n0] - v11[n0]).mean(0)
        Bn = np.sqrt(np.maximum((raw * K) ** 2 - b ** 2, 1e-6))
        np.save(kit / f"extra_{ref}_rows.npy", S.astype(np.float32))
        out[ref] = {"vars": vs, "score": sc, "desc": desc, "B_n0": Bn.round(4).tolist()}
        print(ref, out[ref])
    prior["extras"] = out
    (kit / "prior.json").write_text(json.dumps(prior, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
