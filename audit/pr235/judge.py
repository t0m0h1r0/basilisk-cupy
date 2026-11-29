"""監修：保存した値に細工をして、判定の関数が失敗した本を通すかを確かめる。usage: PYTHONPATH=. python audit/pr235/judge.py"""
import copy, json
from cases import r0_eval as E

d = json.load(open("docs/figures/r0_eval_r0.json"))
res = {r["key"]: r for r in d["runs"]} if isinstance(d["runs"], list) else d["runs"]
conf = E.config("conserving-base")
base = {r["key"]: r for r in json.load(open("docs/figures/r0_eval_conserving-base.json"))["runs"]} if isinstance(d["runs"], list) \
    else json.load(open("docs/figures/r0_eval_conserving-base.json"))["runs"]
print("R7 conserving-base as stored:", E.r7_judge(conf, base, False)["pass"])
# every run of this configuration at N = 128 blows up after a few steps (NaN: static_drop keeps the umax reached before it)
bad = copy.deepcopy(base)
for k, r in bad.items():
    if k.startswith("R7|conserving-base|128|"):
        r["failed"], r["umax"] = "blow-up at t = 0.0100", 1e-6
print("R7 with all N = 128 runs failed early (NaN), umax left small:", E.r7_judge(conf, bad, False)["pass"])
# the comparison runs are missing
gone = {k: v for k, v in base.items() if not k.startswith("R7|basilisk|")}
print("R7 with the (i) runs missing:", E.r7_judge(conf, gone, False)["pass"])
