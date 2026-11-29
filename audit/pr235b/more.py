"""usage: PYTHONPATH=.:tests python audit/pr235b/more.py"""
import sys
sys.path.insert(0, "tests")
from cases import r0_eval as E
from cases import r0_eval_judge as J
from test_r0_eval_judge import CONF, fake_run

# R11 case 2: every comparison run diverged (empty comparison)
keys = [k for k, *_ in E.ROWS["R11"](CONF, False)]
res = {k: fake_run(k, kw) for k, c, fn, kw in E.ROWS["R11"](CONF, False)}
for k in keys:
    if k.startswith("R11|") and "|r0|" not in k:
        res[k].update(failed="blow-up")
out = E.j_r11(CONF, res, False, keys)
print("R11 all comparisons diverged:", {m: (v["status"], v.get("agrees")) for m, v in out["measures"].items() if m.startswith("case2")})
# R1(b): the field files are not part of the data; synthetic runs are judged from whatever lies in /tmp
conf = dict(CONF, name="basilisk")
res = {k: {"errors": [{"steps": 100}], "t": 1.0} for k, *_ in E.ROWS["R1"](conf, False) if k.startswith("R1b|")}
out = E.j_r1(conf, res, False, list(res))
for m, v in out["measures"].items():
    if m.startswith("b|"):
        print("R1", m, "with made-up runs ->", v["status"], "coefficient", v.get("coefficient"))
