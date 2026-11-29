"""必須の値が欠けた入力で PASS が返る例（R1・R4・R8）。usage: PYTHONPATH=.:tests python audit/pr235b/false_pass.py"""
import sys
sys.path.insert(0, "tests")
from cases import r0_eval as E
from test_r0_eval_judge import CONF, fake_run

# R1(a): second-order errors everywhere; then one run keeps only 2 of the 3 times
keys = [k for k, *_ in E.ROWS["R1"](CONF, False) if k.startswith("R1a|")]
res = {k: {"errors": [{"max": float(k.split("|")[-1]) ** -2, "rms": float(k.split("|")[-1]) ** -2, "steps": 100}] * 3}
       for k in keys}
E.R1B = None
out = E.j_r1(CONF, res, False, keys)
a = {m: v for m, v in out["measures"].items() if m.startswith("a|")}
print("R1(a) complete:", {v["status"] for v in a.values()})
x = next(k for k in keys if k.endswith("|256"))
res[x]["errors"] = res[x]["errors"][:2]
out = E.j_r1(CONF, res, False, keys)
bad = {m: v["status"] for m, v in out["measures"].items() if m.startswith("a|") and v["status"] != "PASS"}
print("R1(a), one run without t = 1/2: non-PASS measures", {m: type(s).__name__ for m, s in bad.items()})
from cases import r0_eval_judge as J
print("   worst() of the (a) measures:", J.worst(v["status"] for m, v in out["measures"].items() if m.startswith("a|")))

# R8: one run without a required value
keys = [k for k, *_ in E.ROWS["R8"](CONF, False)]
res = {k: fake_run(k, kw) for k, c, fn, kw in E.ROWS["R8"](CONF, False)}
print("R8 complete:", E.j_r8(CONF, res, False, keys)["status"])
del res[keys[0]]["dt_min"]
print("R8, one run without dt_min:", E.j_r8(CONF, res, False, keys)["status"])
