"""April (16-30) was never used to select anything: do the newer kernel ideas still help there?
Weights are fitted on the May/June dev folds only."""
import json
from common import *
import combine_lib as C
import stack
import amre_train as A

folds = list(A.DEV_FOLDS)
have = [n for n in C.available(folds) if (n, "apr") in C.OOF]
groups = {"global_kernels": [n for n in have if n.startswith("kr_")],
          "plus_regional": [n for n in have if n.startswith(("kr_", "rk_"))],
          "plus_new_ideas": [n for n in have if n.startswith(("kr_", "rk_", "k_"))]}
T = C.truth("apr")
res = {g: {"n": len(m), "april": score(stack.apply(m, stack.fit(m, folds), "apr"), T)[0], "dev_lofo": stack.lofo(m)["mean"]}
       for g, m in groups.items()}
(ROOT / "results" / "april_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
