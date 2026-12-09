"""New kernel hypotheses on dev folds: single score and marginal gain inside the current ensemble (leave-one-fold-out,
hour-aware weights). Predictions are cached in results/cache. Holdout is not used."""
import csv, json, sys, time
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack

B = A.CFG["kernels"]["rk_grid43"]
R32 = {**B, "sigma": 0.4, "sectors": [3, 2]}
AM = A.CFG["kernels"]["rk_amre43"]
VARIANTS = {
    "n_parity": B,
    "n_recent45": {**R32, "base_days": 45}, "n_recent21": {**R32, "base_days": 21},
    "n_beta3": {**R32, "beta": 0.3}, "n_beta6": {**R32, "beta": 0.6},
    "n_windchan": {**R32, "chan": [0.5, 0.7, 1.4, 1.4]}, "n_thermchan": {**R32, "chan": [1.4, 1.4, 0.6, 0.6]},
    "n_extra": {**R32, "extra": True}, "n_slow": {**R32, "slow": [-24, -18, -12, -9]},
    "n_matern": {**R32, "kern": "matern", "ell": 2.0}, "n_arccos": {**R32, "kern": "arccos", "lam": 0.6},
    "n_arccos_amrelags": {**R32, "kern": "arccos", "lam": 0.6, "lags": [-6, -3, 0], "cur": 2},
    "n_long": {**R32, "lags": [-9, -6, -3, 0], "cur": 3},
    "n_am_recent": {**AM, "base_days": 45}, "n_am_extra": {**AM, "extra": True}, "n_am_beta": {**AM, "beta": 0.4},
    # second generation: combinations of the ideas that added something
    "c_beta_extra": {**R32, "beta": 0.6, "extra": True},
    "c_beta_extra_rec": {**B, "beta": 0.6, "extra": True, "base_days": 21},
    "c_beta1_extra": {**B, "beta": 1.0, "extra": True},
    "c_wind_beta_extra": {**R32, "beta": 0.6, "extra": True, "chan": [0.6, 0.8, 1.3, 1.3, 1.3, 1.0, 1.0, 0.6]},
    "c_am_extra_beta": {**AM, "extra": True, "beta": 0.5},
    "c_am_extra_beta_rec": {**AM, "extra": True, "beta": 0.5, "base_days": 30},
    "c_am_extra_lags": {**AM, "extra": True, "beta": 0.4, "lags": [-6, -3, 0, 3]},
    "c_am_extra_g54": {**AM, "extra": True, "beta": 0.6, "sectors": [5, 4], "sigma": 0.22, "local": 0.95},
}

def main(names, tag="probe3"):
    folds = list(A.DEV_FOLDS)
    base = C.REG + C.NN
    ref = stack.lofo(base)
    print("current ensemble", ref, flush=True)
    out = {}
    with open(ROOT / "experiments" / "registry.csv", "a", newline="") as f:
        w = csv.writer(f)
        for n in names:
            t0 = time.time(); s = []
            for fold in folds:
                file = C.CACHE / f"{n}__{fold}.npy"
                if not file.exists():
                    np.save(file, A.kernel_fit_predict(C.D, *C.rows(fold), VARIANTS[n]).numpy())
                sc, r = score(np.load(file), C.truth(fold)); s.append(sc)
                w.writerow([n, tag, str(VARIANTS[n]), fold, round(sc, 5), *r.values(), 0, "cpu"])
            ens = stack.lofo(base + [n])
            out[n] = {"single": float(np.mean(s)), "folds": s, "ensemble": ens["mean"], "gain": ens["mean"] - ref["mean"]}
            f.flush()
            (ROOT / "results" / f"{tag}.json").write_text(json.dumps({"reference": ref, "variants": out}, indent=1))
            print(f"{n:18s} single {np.mean(s):.4f} {np.round(s, 4)} ensemble {ens['mean']:.4f} gain {ens['mean'] - ref['mean']:+.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
