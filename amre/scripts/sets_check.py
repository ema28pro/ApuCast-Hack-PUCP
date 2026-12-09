"""Why did sub08 drop? Compare member sets and weight shrinkage, leave-one-dev-fold-out (before the 00 UTC step)."""
import json
import numpy as np
from common import *
import combine_lib as C
import stack

load = lambda n: list(json.loads((ROOT / "results" / f"{n}.json").read_text())["members"])
ok = lambda m: [x for x in m if all((x, f) in C.OOF or (C.CACHE / f"{x}__{f}.npy").exists() for f in ("may_a", "may_b", "jun_a", "full"))]
a, b = ok(load("sub07m")), ok(load("sub08base"))
sets = {"sub07": a, "sub08": b, "sub07+3new": a + [x for x in ("e43_m10", "e54", "fx06") if x not in a],
        "union": sorted(set(a) | set(b))}
out = {}
for name, m in sets.items():
    for shrink in (0.01, 0.1):
        r = stack.lofo(m, shrink=shrink)
        out[f"{name}|{shrink}"] = r
        print(f"{name:11s} n={len(m):3d} shrink={shrink}", {k: round(v, 5) for k, v in r.items()}, flush=True)
(ROOT / "results" / "sets_check.json").write_text(json.dumps(out, indent=1))
