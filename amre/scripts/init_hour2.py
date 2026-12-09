"""Refine the 00 UTC specialist and measure what it does to the whole-ensemble score."""
import json
import numpy as np
from common import *
import init_hour as H
from init_hour import X, Y, t, h, FOLDS_

sd = X.reshape(-1, 4).std(0)
RH, T = np.clip(X[..., 0], 1, 100), X[..., 1]
e = RH / 100 * 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
Z = np.concatenate([X / sd, ((e - e.mean()) / e.std())[..., None]], -1).astype(np.float32)   # + vapour pressure
d = np.array([s[:8] for s in t])


def block(Xs, k):
    c = Xs.shape[-1]
    fy = (H.wlat - H.glat[0]) / (H.glat[1] - H.glat[0]); fx = (H.wlon - H.glon[0]) / (H.glon[1] - H.glon[0])
    y0 = np.clip(np.floor(fy).astype(int) - (k // 2 - 1), 0, 17 - k); x0 = np.clip(np.floor(fx).astype(int) - (k // 2 - 1), 0, 13 - k)
    iy = (y0[:, None] + np.arange(k))[:, None, :, None]; ix = (x0[:, None] + np.arange(k))[None, :, None, :]
    return Xs[:, iy, ix].reshape(len(Xs), 2450, k * k * c)


CONFIGS = {"k2": [(X / sd, 2, 0.1)], "k2_soft": [(X / sd, 2, 0.02)], "k2_e": [(Z, 2, 0.1)], "k3_e": [(Z, 3, 0.3)],
           "k2+k4": [(X / sd, 2, 0.1), (X / sd, 4, 1.0)], "e_mix": [(Z, 2, 0.1), (Z, 2, 0.02), (Z, 4, 1.0)]}


def specialist(name, trm, vam):
    P = 0
    for Xs, k, lam in CONFIGS[name]:
        F = block(Xs, k)
        P = P + H.ridge_pixels(F[trm], Y[trm].reshape(trm.sum(), 2450, 4), F[vam], lam).reshape(-1, 70, 35, 4)
    P /= len(CONFIGS[name]); P[..., 0] = P[..., 0].clip(0, 100)
    return P


if __name__ == "__main__":
    res = {}
    for name in CONFIGS:
        r = []
        for fold in FOLDS_:
            trm, vam = split(t, fold); P = specialist(name, trm & (h == 0), vam & (h == 0))
            r.append(rmse(P, Y[vam & (h == 0)]) / SCALE)
        res[name] = np.round(np.mean(r, 0), 4).tolist()
        print(name, res[name], "mean", round(float(np.mean(r)), 4), flush=True)
    # effect on the full ensemble (strong members, hour-aware weights, leave-one-fold-out)
    import amre_train as A
    import combine_lib as C
    import stack
    folds = list(A.DEV_FOLDS)
    names = [n for n in C.available(folds) if (n, "full") in C.OOF]
    strength = {n: np.mean([score(C.get(n, f), C.truth(f))[0] for f in folds]) for n in names}
    top = sorted(names, key=strength.get, reverse=True)[:30]
    best = min(res, key=lambda n: np.mean(res[n]))
    out = {"specialist": best, "rmse_over_scale": res, "folds": {}}
    for held in folds:
        W = stack.fit(top, [f for f in folds if f != held]); P = stack.apply(top, W, held)
        rows = C.rows(held)[1]; zero = h[rows] == 0
        fold = next(f for f in FOLDS if f[0] == held); trm, vam = split(t, fold)
        S = specialist(best, trm & (h == 0), vam & (h == 0))
        before = score(P, C.truth(held))
        err0 = rmse(P[zero], C.truth(held)[zero]) / SCALE
        P[zero] = S
        after = score(P, C.truth(held))
        out["folds"][held] = {"before": before[0], "after": after[0], "blend_err_00": np.round(err0, 4).tolist()}
        print(held, round(before[0], 5), "->", round(after[0], 5), "blend 00 err", np.round(err0, 3), flush=True)
    out["gain"] = float(np.mean([v["after"] - v["before"] for v in out["folds"].values()]))
    print("mean gain", round(out["gain"], 5), "specialist", best)
    (ROOT / "results" / "init_gain.json").write_text(json.dumps(out, indent=1))
