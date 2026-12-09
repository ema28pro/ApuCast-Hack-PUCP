"""Improved 00 UTC specialist (idea from the data investigator): average with a per-pixel kernel ridge and drop the
duplicated day 2024-03-11. Verified here on five periods; if it wins in all of them, the CHANGE it makes is added to
the 00 UTC rows of the team's best file (their own level corrections are preserved). Never submits."""
import io, sys, zipfile
import numpy as np
import pandas as pd
from common import *
import init_hour as H
import init_hour2 as S

X, Y, t, h, d = S.X, S.Y, S.t, S.h, S.d
N = 2450


def kern(Ftr, Ytr, Fva, g=0.2, w=1.0, lam=0.1):
    A = Ftr.transpose(1, 0, 2).astype(np.float64); B = Fva.transpose(1, 0, 2).astype(np.float64)
    T = Ytr.reshape(len(Ytr), N, 4).transpose(1, 0, 2).astype(np.float64)
    mu = A.mean(1, keepdims=True); A = A - mu; B = B - mu; my = T.mean(1, keepdims=True); T = T - my
    out = []
    for s in range(0, N, 245):
        a, b = A[s:s + 245], B[s:s + 245]
        K = a @ a.transpose(0, 2, 1); Kb = b @ a.transpose(0, 2, 1)
        na = (a * a).sum(2); nb = (b * b).sum(2); scale = na.mean(1)[:, None, None] * 2
        Da = np.maximum(na[:, :, None] + na[:, None] - 2 * K, 0); Db = np.maximum(nb[:, :, None] + na[:, None] - 2 * Kb, 0)
        c = w * scale / 2
        K = K + c * np.exp(-g * Da / scale); Kb = Kb + c * np.exp(-g * Db / scale)
        out.append(Kb @ np.linalg.solve(K + lam * np.eye(K.shape[1]), T[s:s + 245]))
    P = (np.concatenate(out) + my).transpose(1, 0, 2).reshape(-1, 70, 35, 4).astype(np.float32)
    P[..., 0] = P[..., 0].clip(0, 100)
    return P


F2 = S.block(S.Z, 2)
periods = FOLDS + [("holdout", "2024061600", "2024063023"), ("apr", "2024041600", "2024043023")]
gains = {}
for fold in periods:
    trm, vam = split(t, fold); trm = trm & (h == 0); vam = vam & (h == 0)
    clean = trm & (d != "20240311")
    old = S.specialist("e_mix", trm, vam)
    new = (S.specialist("e_mix", clean, vam) + kern(F2[clean], Y[clean], F2[vam])) / 2
    a, b = rmse(old, Y[vam]) / SCALE, rmse(new, Y[vam]) / SCALE
    gains[fold[0]] = float((a - b).mean() / 8)           # 00 UTC is one of the eight scored hours
    print(f"{fold[0]:8s} error 00 UTC antes {a.mean():.4f} despues {b.mean():.4f} | score aprox {gains[fold[0]]:+.5f}", flush=True)
print("gana en", sum(v > 0 for v in gains.values()), "de", len(gains), "periodos | media", round(float(np.mean(list(gains.values()))), 5))
if min(gains.values()) <= 0:
    sys.exit("No gana en todos los periodos: no se aplica.")

# apply the change to the team's best file
te = load("test"); tte = te["times"]; zero = hours(tte) == 0


def vapour(Z):
    rh, T = np.clip(Z[..., 0], 1, 100), Z[..., 1]
    return rh / 100 * 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


sd = H.X.reshape(-1, 4).std(0)
e_tr = vapour(H.X); m, s = e_tr.mean(), e_tr.std()
Zte = np.concatenate([te["X"] / sd, ((vapour(te["X"]) - m) / s)[..., None]], -1).astype(np.float32)
train0 = h == 0; clean = train0 & (d != "20240311")


def spec(mask):  # the e_mix specialist on the test days
    sd_ = H.X.reshape(-1, 4).std(0)
    P = 0
    for src_tr, src_te, k, lam in [(S.Z, Zte, 2, 0.1), (S.Z, Zte, 2, 0.02), (H.X / sd_, te["X"] / sd_, 4, 1.0)]:
        Ftr, Fte = S.block(src_tr, k), S.block(src_te.astype(np.float32), k)
        P = P + H.ridge_pixels(Ftr[mask], Y[mask].reshape(mask.sum(), N, 4), Fte[zero], lam)
    P = (P / 3).reshape(-1, 70, 35, 4); P[..., 0] = P[..., 0].clip(0, 100)
    return P


# CONFIGS["e_mix"] uses the vapour-pressure features for all three members
def spec_emix(mask):
    P = 0
    for k, lam in [(2, 0.1), (2, 0.02), (4, 1.0)]:
        P = P + H.ridge_pixels(S.block(S.Z, k)[mask], Y[mask].reshape(mask.sum(), N, 4), S.block(Zte, k)[zero], lam)
    P = (P / 3).reshape(-1, 70, 35, 4); P[..., 0] = P[..., 0].clip(0, 100)
    return P


old = spec_emix(train0)
new = (spec_emix(clean) + kern(F2[clean], Y[clean], S.block(Zte, 2)[zero])) / 2
delta = new - old

raw = next((ROOT / "external" / "team_d01").iterdir()).read_bytes()
for _ in range(2):
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw)); raw = z.read(z.namelist()[0])
sub = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
parts = sub["id"].str.split("_", expand=True)
pos = {x: i for i, x in enumerate(tte[zero])}
mask = parts[0].isin(pos).values
ti = parts[0][mask].map(pos).values.astype(int); r = parts[1][mask].values.astype(int); c = parts[2][mask].values.astype(int)
sub.loc[mask, VARS] = np.round(sub.loc[mask, VARS].values + delta[ti, r, c].astype(np.float64), 3)
sub["RH"] = sub["RH"].clip(0, 100)
sample = pd.read_csv(find("sample_submission.csv"), usecols=["id"])
assert sub["id"].equals(sample["id"]) and np.isfinite(sub[VARS].values).all() and sub["T"].between(220, 340).all()
sub.to_csv(ROOT / "submissions" / "final_D01_00plus.csv", index=False)
print("escrito final_D01_00plus.csv | cambio medio a las 00 / escala:",
      np.round(np.sqrt((delta ** 2).mean((0, 1, 2))) / SCALE, 4))
