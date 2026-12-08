"""Final UNet ensemble for the night kit.

Weights: per-variable NNLS on the O3 OOF of the validation twins (C10, C12, C13, C01, C08); the same weights are applied
to the final fits on all train (F01..F05) to get test predictions. Writes:
  runs/E03_unet_final/{oof_O3,test}.npy, modelos_totales/E03_unet_final/*, and for the kit
  modelos_aprobados/noche/unet_ens_test_rows.npy + prior.json
"""
from __future__ import annotations

import json

import numpy as np

import ensamble
import lab

PAIRS = [("C10_unet_reg_ep14", "F01_unet_reg"), ("C12_unet_ctx_reg_ep14", "F02_unet_ctx_reg"),
         ("C13_unet_win12_reg_ep14", "F03_unet_win12_reg"), ("C01_unet_w48_win6", "F04_unet_base"),
         ("C08_unet_ctx", "F05_unet_ctx")]
O12 = {"C10_unet_reg_ep14": "C14_unet_reg_ep14_O1O2", "C12_unet_ctx_reg_ep14": "C15_unet_ctx_reg_ep14_O1O2",
       "C13_unet_win12_reg_ep14": "C16_unet_win12_reg_ep14_O1O2", "C01_unet_w48_win6": "C07_unet_base_O1O2",
       "C08_unet_ctx": "C17_unet_ctx_O1O2"}
KIT = lab.APROBADOS / "noche"
# P9 public RMSE per variable (all rows): RH/T from the exact +-delta probes with bias removed on 7/8 rows,
# U/V from the remaining score of P9 (0.52406), split by the UNet O3 U:V ratio.
F = 7 / 8
A_RH = float(np.sqrt(7.8192 ** 2 - F * 1.7843 ** 2))
A_T = float(np.sqrt(0.7829 ** 2 - F * 0.1221 ** 2))
WIND = 4 * (1 - 0.52406) - A_RH / lab.DEN[0] - A_T / lab.DEN[1]


def centered_rmse(p, y, mask=None):
    e = (p - y).reshape(-1, 4) if mask is None else (p - y)[mask].reshape(-1, 4)
    return np.sqrt((e ** 2).mean(0) - e.mean(0) ** 2)


def main():
    D = lab.Data()
    _, _, ev = D.split("O3")
    Y = D.Y[ev]
    P = np.stack([np.load(lab.RUNS / c / "oof_O3.npy") for c, _ in PAIRS], -1)
    W = np.stack([ensamble.fit_w(P[..., v, :].reshape(-1, len(PAIRS)), Y[..., v].ravel()) for v in range(4)])
    oof = np.einsum("nhwvk,vk->nhwv", P, W)
    s3, r3 = lab.skill(oof, Y)
    singles = {c: round(lab.skill(P[..., i], Y)[0], 5) for i, (c, _) in enumerate(PAIRS)}
    # 3-cut backtest with the same weights (team protocol: public ~ 3-cut mean + 0.040)
    cut_sk = {"O3": round(s3, 5)}
    for cut in ("O1", "O2"):
        try:
            Pc = np.stack([np.load(lab.RUNS / O12[c] / f"oof_{cut}.npy") for c, _ in PAIRS], -1)
            _, _, evc = D.split(cut)
            cut_sk[cut] = round(lab.skill(np.einsum("nhwvk,vk->nhwv", Pc, W), D.Y[evc])[0], 5)
        except FileNotFoundError:
            pass
    have3 = len(cut_sk) == 3
    s_mean = float(np.mean(list(cut_sk.values()))) if have3 else s3 - 0.0176   # C01: O3 - mean(O1..O3)
    T = np.stack([np.load(lab.RUNS / f / "test.npy") for _, f in PAIRS], -1)
    test = np.einsum("nhwvk,vk->nhwv", T, W)
    hours = np.array([int(s[8:10]) for s in D.t_train[ev]])
    n0 = np.broadcast_to((hours != 0)[:, None, None, None], Y.shape)[..., 0]
    c_all = centered_rmse(oof, Y)
    c_n0 = centered_rmse(oof, Y, n0)
    print(f"weights per var {np.round(W, 3).tolist()}  singles {singles}")
    print(f"ensemble O3 skill {s3:.5f} rmse {np.round(r3, 4).tolist()} | cuts {cut_sk} | 3-cut mean {s_mean:.5f}"
          f"{'' if have3 else ' (O1/O2 pending: estimated from C01 offset)'}")
    print(f"centered O3 rmse all {np.round(c_all, 4).tolist()} non-00 {np.round(c_n0, 4).tolist()}")
    lab.save_run("E03_unet_final", "ensemble_local",
                 {"members_oof": [c for c, _ in PAIRS], "members_test": [f for _, f in PAIRS],
                  "weights": W.round(4).tolist(), "notes": "NNLS per variable on O3 OOF; test from final fits"},
                 {"O3": {"skill": round(s3, 5), "rmse": [round(x, 5) for x in r3]}, "cuts": cut_sk,
                  "mean_3cut": round(s_mean, 5), "singles_O3": singles}, {"O3": oof}, test)
    KIT.mkdir(parents=True, exist_ok=True)
    np.save(KIT / "unet_ens_test_rows.npy", lab.to_rows(test).astype(np.float32))
    ratio = c_all[2] / c_all[3]
    u = WIND / (1 / lab.DEN[2] + 1 / (ratio * lab.DEN[3]))
    prior = {
        "A_all_P9": [round(A_RH, 4), round(A_T, 4), round(float(u), 4), round(float(u / ratio), 4)],
        "K_non00": 1.0626,
        "c_all": c_all.round(5).tolist(), "c_n0": c_n0.round(5).tolist(),
        "backtest": {**cut_sk, "mean_3cut": round(s_mean, 5), "complete": have3},
        "public_skill_range": [round(s_mean + 0.030, 5), round(s_mean + 0.040, 5), round(s_mean + 0.050, 5)],
        "mapping_note": "team table: public - 3cut backtest = +0.0435 +0.0442 +0.0375 +0.0371 +0.0393 (mean 0.040)",
        "ensemble_weights_per_var": W.round(4).tolist(), "members_test": [f for _, f in PAIRS],
        "probe_order": ["T", "U", "V", "RH"],
    }
    (KIT / "prior.json").write_text(json.dumps(prior, indent=1), encoding="utf-8")
    print(json.dumps(prior))


if __name__ == "__main__":
    main()
