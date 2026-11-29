"""E (QA): R4 on the PR's own passing synthetic data, before and after the compound records are given the shape the
real jobs write (no top-level completion / monitor). cwd = tree."""
import sys
sys.path.insert(0, ".")
from tests import test_r0_eval_judge as T
res = T.build()
res = res[0] if isinstance(res, tuple) else res
z = [k for k in res if k.split("|")[0] in ("R5z", "R6z", "R6zx")]
print("compound records in the synthetic data: %d | they carry a top-level completion: %s" % (len(z), all("completion" in res[k] for k in z)))
print("R4 as the tests build it:", T.judge("R4", res)["status"])
real = {k: ({a: b for a, b in v.items() if a not in ("completion", "monitor", "solves")} if k in z else v) for k, v in res.items()}
out = T.judge("R4", real)
print("R4 with the compound records shaped as the real ones:", out["status"], "| MISSING measures:", sum(m["status"] == "MISSING" for m in out["measures"].values()))
