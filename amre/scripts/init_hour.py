"""The 00 UTC target is the first output of a new daily WRF run, so it should be almost a fixed function of GFS 00.
Specialist trained only on 00 UTC samples: per-pixel ridge on the surrounding GFS points. Dev folds + April."""
import json
import numpy as np
from common import *

tr, st = load("train"), static()
X, Y, t = tr["X"], tr["Y"], tr["times"]
h = hours(t)
glat, glon, wlat, wlon = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
FOLDS_ = FOLDS + [("apr", "2024041600", "2024043023")]


def neighbourhood(Xs, k):
    """(n, 2450, k*k*4): the k x k block of GFS points around every WRF pixel."""
    fy = (wlat - glat[0]) / (glat[1] - glat[0]); fx = (wlon - glon[0]) / (glon[1] - glon[0])
    y0 = np.clip(np.floor(fy).astype(int) - (k // 2 - 1), 0, 17 - k); x0 = np.clip(np.floor(fx).astype(int) - (k // 2 - 1), 0, 13 - k)
    iy = (y0[:, None] + np.arange(k))[:, None, :, None]; ix = (x0[:, None] + np.arange(k))[None, :, None, :]
    return Xs[:, iy, ix].reshape(len(Xs), 70 * 35, k * k * 4)


def ridge_pixels(Ftr, Ytr, Fva, lam):
    """Independent ridge per pixel (dual form: few samples, many features)."""
    mu, my = Ftr.mean(0), Ytr.mean(0)
    A = (Ftr - mu).transpose(1, 0, 2).astype(np.float64); B = (Fva - mu).transpose(1, 0, 2).astype(np.float64)
    T = (Ytr - my).transpose(1, 0, 2).astype(np.float64)
    out = np.empty((len(Fva),) + Ytr.shape[1:], np.float32)
    for s in range(0, A.shape[0], 245):
        a, b, y = A[s:s + 245], B[s:s + 245], T[s:s + 245]
        K = a @ a.transpose(0, 2, 1) + lam * np.eye(a.shape[1])
        out[:, s:s + 245] = (b @ a.transpose(0, 2, 1) @ np.linalg.solve(K, y)).transpose(1, 0, 2)
    return out + my


if __name__ == "__main__":
    I = interp_to_wrf(X, st)
    res = {}
    for k, lam, scale_inputs in [(0, 0, 0), (2, 0.1, 1), (4, 0.1, 1), (4, 1.0, 1), (4, 0.01, 1), (6, 0.1, 1)]:
        sd = X.reshape(-1, 4).std(0)
        F = neighbourhood(X / sd, k) if k else None
        for fold in FOLDS_:
            trm, vam = split(t, fold); trm &= h == 0; vam &= h == 0
            if k == 0:  # reference: interpolated GFS plus the mean 00 UTC bias
                P = I[vam] + (Y[trm] - I[trm]).mean(0)
            else:
                P = ridge_pixels(F[trm], Y[trm].reshape(trm.sum(), 2450, 4), F[vam], lam).reshape(-1, 70, 35, 4)
            P[..., 0] = P[..., 0].clip(0, 100)
            r = rmse(P, Y[vam]) / SCALE
            res.setdefault(f"k{k}_lam{lam}", {})[fold[0]] = np.round(r, 4).tolist()
        v = res[f"k{k}_lam{lam}"]
        print(f"k={k} lam={lam} RMSE/scale [RH,T,U,V] per fold:", v, "| mean", np.round(np.mean(list(v.values()), 0), 4), flush=True)
    (ROOT / "results" / "init_hour.json").write_text(json.dumps(res, indent=1))
