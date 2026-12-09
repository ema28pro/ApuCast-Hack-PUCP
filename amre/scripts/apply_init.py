"""Replace the 00 UTC rows of a submission with the specialist trained on every 00 UTC training sample.
Usage: python apply_init.py sub05.csv sub06.csv"""
import sys
import numpy as np
import pandas as pd
from common import *
import init_hour as H
import init_hour2 as H2

source, target = (ROOT / "submissions" / a for a in sys.argv[1:3])
assert not target.exists(), "choose a new name"
te = load("test")
tte = te["times"]
sd = H.X.reshape(-1, 4).std(0)
zero = hours(tte) == 0
train0 = H.h == 0


def vapour(X):
    RH, T = np.clip(X[..., 0], 1, 100), X[..., 1]
    return RH / 100 * 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


e_tr = vapour(H.X); m, s = e_tr.mean(), e_tr.std()
Ztr = np.concatenate([H.X / sd, ((e_tr - m) / s)[..., None]], -1).astype(np.float32)
Zte = np.concatenate([te["X"] / sd, ((vapour(te["X"]) - m) / s)[..., None]], -1).astype(np.float32)
P = 0
for Atr, Ate, k, lam in [(Ztr, Zte, 2, 0.1), (Ztr, Zte, 2, 0.02), (Ztr, Zte, 4, 1.0)]:  # the "e_mix" specialist
    P = P + H.ridge_pixels(H2.block(Atr, k)[train0], H.Y[train0].reshape(train0.sum(), 2450, 4), H2.block(Ate, k)[zero], lam)
P = (P / 3).reshape(-1, 70, 35, 4); P[..., 0] = P[..., 0].clip(0, 100)

sub = pd.read_csv(source)
parts = sub["id"].str.split("_", expand=True)
pos = {t: i for i, t in enumerate(tte[zero])}
mask = parts[0].isin(pos).values
ti = parts[0][mask].map(pos).values.astype(int); r = parts[1][mask].values.astype(int); c = parts[2][mask].values.astype(int)
old = sub.loc[mask, VARS].values.copy()
sub.loc[mask, VARS] = np.round(P[ti, r, c].astype(np.float64), 3)
assert mask.sum() == len(pos) * 2450 and len(sub) == 646800 and np.isfinite(sub[VARS].values).all()
assert sub["RH"].between(0, 100).all() and sub["T"].between(220, 340).all() and sub[["U", "V"]].abs().values.max() < 60
sample = pd.read_csv(find("sample_submission.csv"), usecols=["id"])
assert sub["id"].equals(sample["id"])
sub.to_csv(target, index=False)
change = np.sqrt(((sub.loc[mask, VARS].values - old) ** 2).mean(0)) / SCALE
print(f"{target.name}: replaced {mask.sum()} rows ({len(pos)} times); mean change at 00 UTC / scale:", np.round(change, 3))
