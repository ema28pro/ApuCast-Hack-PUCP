"""Judge new members: dev folds, 15-day-gap folds, April, error decorrelation and marginal ensemble gain.
Usage: analyze_probe.py PREFIX [reference_name]"""
import json, sys
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack

prefix = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "p_ref"
dev = list(A.DEV_FOLDS)
new = [n for n in C.available(dev) if n.startswith(prefix)]
base = [n for n in C.available(dev) if not n.startswith(prefix) and ((n, "full") in C.OOF or (C.CACHE / f"{n}__full.npy").exists())]
T = {f: C.truth(f) for f in dev + ["apr", "gap_b", "gap_c"]}
one = lambda n, f: score(C.get(n, f), T[f])[0] if (n, f) in C.OOF else None
# compact reference ensemble (the 24 strongest earlier members) keeps this analysis fast
strength = {n: np.mean([score(C.get(n, f), T[f])[0] for f in dev]) for n in base}
base = sorted(base, key=strength.get, reverse=True)[:24]
base_score = stack.lofo(base)["mean"]
out = {"base_members": len(base), "base_lofo": base_score, "variants": {}}
Rref = {f: C.get(ref, f) - T[f] for f in dev}
for n in new:
    d = [one(n, f) for f in dev]; g = [one(n, f) for f in ("gap_b", "gap_c")]
    cor = np.mean([np.corrcoef((C.get(n, f) - T[f])[..., v].ravel()[::5], Rref[f][..., v].ravel()[::5])[0, 1]
                   for f in dev for v in range(4)])
    out["variants"][n] = {"dev": float(np.mean(d)), "gap": None if None in g else float(np.mean(g)), "apr": one(n, "apr"),
                          "corr_ref": float(cor), "gain": stack.lofo(base + [n])["mean"] - base_score}
out["all_new"] = stack.lofo(base + new)["mean"]
(ROOT / "results" / f"analyze_{prefix.rstrip('_')}.json").write_text(json.dumps(out, indent=1))
print("base", len(base), round(base_score, 5), "| all new together", round(out["all_new"], 5))
for n, v in sorted(out["variants"].items(), key=lambda x: -x[1]["dev"]):
    print(f"{n:14s}", " ".join(f"{k}={'-' if x is None else format(x, '.4f')}" for k, x in v.items()))
