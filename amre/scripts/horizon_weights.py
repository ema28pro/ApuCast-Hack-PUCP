"""Do weights that suit a 15-day gap transfer better than weights fitted on the usual (short-horizon) dev folds?
Members with predictions on both gap folds. Fit on one gap block, score the other; compare with dev-fitted weights."""
import json
import numpy as np
from common import *
import amre_train as A
import combine_lib as C
import stack

gaps, dev = ["gap_b", "gap_c"], list(A.DEV_FOLDS)
names = [n for n in C.available(dev + gaps) if (n, "full") in C.OOF]
out = {"members": len(names)}
for held in gaps:
    other = [g for g in gaps if g != held][0]
    sc = lambda W: score(stack.apply(names, W, held), C.truth(held))[0]
    wd, wg = stack.fit(names, dev), stack.fit(names, [other])
    out[held] = {"dev_weights": sc(wd), "gap_weights": sc(wg), "half_half": sc((wd + wg) / 2)}
    print(held, out[held], flush=True)
loo = lambda extra: np.mean([score(stack.apply(names, stack.fit(names, [f for f in dev if f != h] + extra), h), C.truth(h))[0] for h in dev])
out["dev_cost"] = {"dev_only": float(loo([])), "dev_plus_gaps": float(np.mean(
    [score(stack.apply(names, stack.fit(names, [f for f in dev if f != h] + [g for g in gaps]), h), C.truth(h))[0] for h in dev]))}
print(out["dev_cost"])
(ROOT / "results" / "horizon_weights.json").write_text(json.dumps(out, indent=1))
