"""Shared access to cached member predictions: CPU kernels (results/cache) and any Kaggle job (kaggle_output/*/oof)."""
import re
from collections import defaultdict
import numpy as np
from common import ROOT
import amre_train as A
import ultra_probe as U

pool = {**U.CONFIGS, **U.SWEEP}
REG = ["A_mix", "A_mix_past", "A_rbf", "A_mix_regional", "U_clock", "U_regional", "U_narrow",
       "S_grid43", "S_loc100", "S_grid54", "S_amre_grid43"]
NN = ["rs19", "rs25", "rs20", "rs10", "rs15"]
CACHE = ROOT / "results" / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
D = U.D


def oof_index():
    """(name, fold) -> prediction files from Kaggle jobs, one per seed (the newest copy of each)."""
    found = defaultdict(dict)
    for f in sorted((ROOT / "kaggle_output").glob("*/amre_state/oof/*.npz"), key=lambda p: p.stat().st_mtime):
        m = re.match(r"(.+)__([a-z_]+)__s(\d+)\.npz", f.name)
        if m:
            found[m[1], m[2]][int(m[3])] = f
    return found


OOF = oof_index()


def available(folds):
    """Every member that has predictions for all the given folds."""
    names = {n for n, _ in OOF} | {f.name.split("__")[0] for f in CACHE.glob("*__*.npy")}
    return sorted(n for n in names if all((CACHE / f"{n}__{f}.npy").exists() or (n, f) in OOF for f in folds))


def rows(fold):
    trn, val = D.masks(fold)
    return trn, val[D.stamp[val].hour % 3 == 0]


def truth(fold):
    return D.Y[rows(fold)[1]].numpy()


def clim(fold):
    trn, val = rows(fold)
    return A.climatology(D, trn, 0)[D.hour[val]].numpy()


def get(name, fold):
    f = CACHE / f"{name}__{fold}.npy"
    if f.exists():
        return np.load(f)
    if (name, fold) in OOF:
        files = OOF[name, fold]
        seeds = sorted(files) if fold == "full" else [min(files)]
        return np.mean([np.load(files[s])["q"].astype(np.float32) * A.Q_STEP + A.Q_OFF for s in seeds], 0)
    np.save(f, U.predict(*rows(fold), pool[name]))
    return np.load(f)
