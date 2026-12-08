"""Expected public gain of blending V11 with a local model, without spending submissions.

For a variable v, with e_V = V11 error and Delta = M - V11 (known on test, no labels needed):
    RMSE(alpha)^2 = A^2 + alpha * (B^2 - A^2 - D^2) + alpha^2 * D^2
A = V11 public RMSE (measured by probes), D = RMS(Delta) on test rows, B = model public RMSE (unknown).
Everything is de-meaned (the builder removes the blend's bias), so A, B, D are centered values.
B is scanned over scenarios: the model's public skill equals its O3 skill (pessimistic) or is
easier by +0.02/+0.04 like the team's backtest->public mapping.

python estimar_blend.py --model E03 [--cut O3]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import aprobar
import lab

A_PUB = {"RH": 7.8192, "T": 0.7829}             # measured V11 public RMSE (probes)
UV_SUM = 4 * (1 - 0.51993) - A_PUB["RH"] / lab.DEN[0] - A_PUB["T"] / lab.DEN[1]   # U/dU + V/dV


def v11_public_rmse(uv_ratio: float) -> np.ndarray:
    u = UV_SUM / (1 / lab.DEN[2] + 1 / (uv_ratio * lab.DEN[3]))
    return np.array([A_PUB["RH"], A_PUB["T"], u, u / uv_ratio])


def curve(A, B, D, alphas):
    return np.sqrt(np.maximum(A ** 2 + alphas * (B ** 2 - A ** 2 - D ** 2) + alphas ** 2 * D ** 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cut", default="O3")
    a = ap.parse_args()
    reg = lab.read_registry() if hasattr(lab, "read_registry") else None
    met = json.loads((lab.TOTALES / a.model / "metrics.json").read_text())
    rm_o3 = np.array(met[a.cut]["rmse"]) if a.cut in met else None
    _, hh = aprobar.ids_hours()
    n0 = hh != 0
    v11 = aprobar.load_rows("V11")[n0]
    m = aprobar.load_rows(a.model)[n0]
    d = m - v11
    D = d.std(0)                                     # centered RMS difference
    bias = np.array([aprobar.B_PUB[v] for v in lab.VARS])
    A = np.sqrt(np.maximum(v11_public_rmse(1.055) ** 2 - bias ** 2, 0))
    print(f"[{a.model}] D (centered RMS model-V11, non-00) = {np.round(D, 4).tolist()}  "
          f"mean shift = {np.round(d.mean(0), 4).tolist()}")
    print(f"V11 centered public RMSE A = {np.round(A, 4).tolist()} (U/V split assumed 1.055)")
    alphas = np.round(np.arange(0, 0.61, 0.05), 2)
    sk_o3 = 1 - np.mean(rm_o3 / lab.DEN)
    for ease in (0.0, 0.02, 0.04):
        target = sk_o3 + ease
        k = (1 - target) / (1 - sk_o3)               # uniform RMSE scale giving that skill
        B = rm_o3 * k
        print(f"\nscenario: model public skill {target:.4f} (O3 {sk_o3:.4f} + {ease})  B={np.round(B, 4).tolist()}")
        for i, v in enumerate(lab.VARS):
            r = curve(A[i], B[i], D[i], alphas)
            gain = (A[i] - r) / lab.DEN[i] / 4
            astar = np.clip((A[i] ** 2 + D[i] ** 2 - B[i] ** 2) / (2 * D[i] ** 2), 0, 1)
            print(f"  {v:2s} alpha*={astar:.3f} gain@alpha*={((A[i] - curve(A[i], B[i], D[i], astar)) / lab.DEN[i] / 4):+.5f} | "
                  + " ".join(f"{al:.2f}:{g:+.5f}" for al, g in zip(alphas[1:], gain[1:])))


if __name__ == "__main__":
    main()
