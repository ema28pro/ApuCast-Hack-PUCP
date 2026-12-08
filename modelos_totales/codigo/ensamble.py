"""Local ensembles of registered models using OOF predictions (no test labels involved).

python ensamble.py --id E01 --models C01,G01 [--cut O3]
Per-variable non-negative weights fitted on the first half of the eval window, scored on the second half
(and also reported in-sample), so the reported skill is not tuned on the same days.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import nnls

import lab


def fit_w(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """P: (n, k) predictions, y: (n,). NNLS then normalize to sum 1."""
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.ones(P.shape[1]) / P.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--cut", default="O3")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    ms = a.models.split(",")
    D = lab.Data()
    _, _, ev = D.split(a.cut)
    Y = D.Y[ev]
    P = np.stack([np.load(lab.RUNS / m / f"oof_{a.cut}.npy") for m in ms], -1)  # (Ne,70,35,4,k)
    days = np.array([s[:8] for s in D.t_train[ev]])
    ud = np.unique(days)
    first = np.isin(days, ud[: len(ud) // 2])
    W = np.zeros((4, len(ms)))
    out_half = np.zeros_like(Y)
    for v in range(4):
        wa = fit_w(P[first, ..., v, :].reshape(-1, len(ms)), Y[first, ..., v].ravel())
        out_half[~first, ..., v] = P[~first, ..., v, :] @ wa
        W[v] = fit_w(P[..., v, :].reshape(-1, len(ms)), Y[..., v].ravel())
    s_half, r_half = lab.skill(out_half[~first], Y[~first])
    singles = {m: round(lab.skill(P[~first, ..., i], Y[~first])[0], 5) for i, m in enumerate(ms)}
    full = np.einsum("nhwvk,vk->nhwv", P, W)
    s_full, r_full = lab.skill(full, Y)
    print(f"[{a.id}] weights per var {dict(zip(lab.VARS, np.round(W, 3).tolist()))}")
    print(f"[{a.id}] 2nd-half honest skill={s_half:.5f} vs singles {singles} | in-sample O3 skill={s_full:.5f}")
    test = None
    if a.final:
        T = np.stack([np.load(lab.RUNS / m / "test.npy") for m in ms], -1)
        test = np.einsum("nhwvk,vk->nhwv", T, W)
    lab.save_run(a.id, "ensemble_local", {"models": ms, "weights": W.round(4).tolist(), "cut": a.cut,
                                           "notes": "NNLS per variable on OOF"},
                 {a.cut: {"skill": round(s_full, 5), "rmse": [round(x, 5) for x in r_full]},
                  "honest_2nd_half": {"skill": round(s_half, 5), "singles": singles}},
                 {a.cut: full}, test)


if __name__ == "__main__":
    main()
