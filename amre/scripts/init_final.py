"""Last check: which 00 UTC variant is best on all five periods? Then apply its change to the team's best file."""
import io, zipfile
import numpy as np
import pandas as pd
from common import *
import init_hour as H
import init_hour2 as S

# reuse the verified kernel (definition only; init_plus.py runs a whole pipeline if imported)
src = (ROOT / "scripts" / "init_plus.py").read_text(encoding="utf-8")
exec(src[src.index("def kern("):src.index("F2 = S.block")])
X, Y, t, h, d = S.X, S.Y, S.t, S.h, S.d
N = 2450
F2, F4 = S.block(S.Z, 2), S.block(S.Z, 4)
periods = FOLDS + [("holdout", "2024061600", "2024063023"), ("apr", "2024041600", "2024043023")]
# (weight of ridge specialist, weight of kernel 2x2, weight of kernel 4x4)
VARIANTS = {"actual 50/50": (0.5, 0.5, 0.0), "mas kernel 35/65": (0.35, 0.65, 0.0), "menos kernel 65/35": (0.65, 0.35, 0.0),
            "tres modelos 40/35/25": (0.4, 0.35, 0.25), "tres modelos 34/33/33": (0.34, 0.33, 0.33)}
res = {k: [] for k in VARIANTS}
for fold in periods:
    trm, vam = split(t, fold); trm = trm & (h == 0); vam = vam & (h == 0)
    clean = trm & (d != "20240311")
    old = rmse(S.specialist("e_mix", trm, vam), Y[vam]) / SCALE
    parts = [S.specialist("e_mix", clean, vam), kern(F2[clean], Y[clean], F2[vam]), kern(F4[clean], Y[clean], F4[vam])]
    for name, w in VARIANTS.items():
        P = sum(wi * p for wi, p in zip(w, parts)); P[..., 0] = P[..., 0].clip(0, 100)
        res[name].append(float((old - rmse(P, Y[vam]) / SCALE).mean() / 8))
    print("periodo listo", fold[0], flush=True)
for name, g in res.items():
    print(f"{name:24s}", np.round(g, 5), "media", round(float(np.mean(g)), 5), "minimo", round(min(g), 5))
ok = {k: v for k, v in res.items() if min(v) > 0}
best = max(ok, key=lambda k: np.mean(ok[k]))
print("elegida:", best)

# build on the test days
te = load("test"); tte = te["times"]; zero = hours(tte) == 0


def vapour(Z):
    rh, T = np.clip(Z[..., 0], 1, 100), Z[..., 1]
    return rh / 100 * 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


sd = X.reshape(-1, 4).std(0)
e_tr = vapour(X); m, s = e_tr.mean(), e_tr.std()
Zte = np.concatenate([te["X"] / sd, ((vapour(te["X"]) - m) / s)[..., None]], -1).astype(np.float32)
train0 = h == 0; clean = train0 & (d != "20240311")


def spec(mask):
    P = 0
    for k, lam in [(2, 0.1), (2, 0.02), (4, 1.0)]:
        P = P + H.ridge_pixels(S.block(S.Z, k)[mask], Y[mask].reshape(mask.sum(), N, 4), S.block(Zte, k)[zero], lam)
    P = (P / 3).reshape(-1, 70, 35, 4); P[..., 0] = P[..., 0].clip(0, 100)
    return P


w = VARIANTS[best]
parts = [spec(clean), kern(F2[clean], Y[clean], S.block(Zte, 2)[zero]), kern(F4[clean], Y[clean], S.block(Zte, 4)[zero])]
new = sum(wi * p for wi, p in zip(w, parts))
delta = new - spec(train0)
raw = next((ROOT / "external" / "team_d01").iterdir()).read_bytes()
for _ in range(2):
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw)); raw = z.read(z.namelist()[0])
sub = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
p = sub["id"].str.split("_", expand=True)
pos = {x: i for i, x in enumerate(tte[zero])}
mask = p[0].isin(pos).values
ti = p[0][mask].map(pos).values.astype(int); r = p[1][mask].values.astype(int); c = p[2][mask].values.astype(int)
sub.loc[mask, VARS] = np.round(sub.loc[mask, VARS].values + delta[ti, r, c].astype(np.float64), 3)
sub["RH"] = sub["RH"].clip(0, 100)
sample = pd.read_csv(find("sample_submission.csv"), usecols=["id"])
assert sub["id"].equals(sample["id"]) and np.isfinite(sub[VARS].values).all() and sub["T"].between(220, 340).all()
sub.to_csv(ROOT / "submissions" / "final_D01_00best.csv", index=False)
print("escrito final_D01_00best.csv")
