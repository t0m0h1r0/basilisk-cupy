"""Judge-level probes on synthetic data built from the job lists (through judge_rows, as evaluate() does)."""
import sys, os, math, copy, importlib
sys.path.insert(0, os.path.dirname(__file__))
from common import E, CONF
T = importlib.import_module("tests.test_r0_eval_judge")

def allruns(rows, conf=CONF):
    res = {}
    for r in rows:
        if E.ROWS.get(r):
            for key, c, fn, kw in E.ROWS[r](conf, False):
                res[key] = T.fake_run(key, kw)
    return res

# 1. R3 must see R2 and R8 total momentum
res = allruns(["R2", "R3", "R8"])
for k, v in res.items():
    if k.startswith("R2|"): v["momentum"] = 1.0
    if k.startswith("R8|"): v["momentum_max"] = 1.0
out = E.judge_rows(CONF, ["R2", "R3", "R8"], res, False)
print("1. all R2/R8 momentum = 1.0 ->", {r: out[r]["status"] for r in out}, "| R3 measures:", sorted(out["R3"]["measures"]))

# 2. R3 for the non-conserving config drops the vortex measurement
b = E.config("basilisk")
res = allruns(["R2", "R3"], b)
print("2. basilisk R3 (vortex not run) ->", E.judge_rows(b, ["R2", "R3"], res, False)["R3"]["status"])

# 3. R5 with the oblique part not run
res = allruns(["R5"]); o = E.judge_rows(CONF, ["R5"], res, False)["R5"]
print("3. R5 (b) on hold ->", o["status"], "|", o.get("pending"))

# 4. R10 with every held / recorded configuration diverged
res = allruns(["R10"])
for k in res:
    p = k.split("|")
    if p[2].startswith("poiseuille") and p[4] == "face": res[k] = {"failed": "blow-up"}
o = E.judge_rows(CONF, ["R10"], res, False)["R10"]
print("4. R10, interface-on-face Poiseuille/force all diverged ->", o["status"])

# 5. required matrix
print("5. R1 flows:", E.R1_FLOWS, "-> ('mix', 0.0) present:", ("mix", 0.0) in E.R1_FLOWS)
print("   rows known to the entry:", sorted(set(E.ROWS) | set(E.MISSING)), "-> A8 present:", "A8" in set(E.ROWS) | set(E.MISSING))

# 6. which real case outputs carry t_end / steps_asked (the truncation check of run_state)
import inspect
from cases import r0_parts, r0_shear, r0p2_pressure_momentum, r0_d2_forms, r0_aligned_free_stream, r0_trials, r0p1_unsteady_viscous
fns = {"static_drop": r0_parts.static_drop, "drop_translation": r0_parts.drop_translation, "shear_layer": r0_parts.shear_layer,
       "bubble": r0_parts.bubble, "hydrostatic": r0p2_pressure_momentum.hydrostatic, "oblique_shear": r0_shear.run,
       "capwave": E.capillary_wave, "layers": E.layers, "events": r0_trials.events, "r1": r0p1_unsteady_viscous.run}
for n, f in fns.items():
    s = inspect.getsource(f)
    print("6. %-16s returns t_end: %-5s steps_asked: %s" % (n, '"t_end": t_end' in s, "steps_asked" in s))
res = allruns(["R2"]); k = next(iter(res))
print("   fake R2 run of the PR's test has keys t/t_end:", "t_end" in res[k], "(real drop_translation: no)")

# 7. R9: a reference shorter than the run is silently used on the overlap only (key of dy = 0 is (0, 0.0))
E._REF[(0, 0.0)] = ({0.004: 0.01}, {"period": 0.4, "damping": 0.7})
r = {"n": 32, "dy": 0.0, "period": 0.4, "damping": 0.7,
     "amplitude": [(0.004, 0.01)] + [(round(0.004 * i, 6), 5.0) for i in range(2, 1000)]}
print("7. reference covers 1 of 999 samples (amplitude 5.0 elsewhere) -> errors:", E._wave_errors(r))
E._REF.clear()

# 8. unknown / unsupported configuration keys are accepted silently
c = E.config({"conserving": True, "fix": True, "time": "d1", "face_density": "mean"})
print("8. config accepted:", c)
