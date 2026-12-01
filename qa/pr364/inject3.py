"""E: the V-2 reading at 16d41e0 with records that carry the keys the real runners now write."""
import sys, os, json, tempfile, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
from prototypes.mac_v2 import v2main as M
os.environ["MAC_V2_Q6_OK"] = "1"
def runs_ok():
    runs = {}
    for k, fn, kw in M.jobs():
        if fn in ("w1", "w2"):
            t_end = kw.get("t_end", 10.0)
            runs[k] = {"dev_max": 1e-14, "mass_max": 0.0, "momentum_max": 0.0, "div_max": 1e-14, "blew": None, "steps": 80, "steps_planned": 80, "T": 1 / 0.37,
                       "t_end": t_end, "series": [(t_end * (i + 1) / 80, 1e-14) for i in range(80)]}
        elif fn == "w3":
            runs[k] = {"blew": None, "div_max": 1e-14, "steps": 100, "steps_planned": 100,
                       "errors": [{"max": 1e-2 / kw["n"] ** 2, "L2": 1e-2 / kw["n"] ** 2} for _ in range(3)]}
        elif fn == "seeded":
            part = {"div_max_t8": 1e-14, "blew": None}
            runs[k] = {"reading": "不成立（発散）" if k.startswith("Q3b") else "伸びない", "n0": 1e-14, "records_complete": True,
                       "S0": dict(part), "attempts": [{"S1": dict(part), "S2": dict(part)}]}
        else:
            runs[k] = {"blew": None}
    return runs
def read(runs):
    d = tempfile.mkdtemp(); M.RECORDS = d + "/r.json"; M.READ_OUT = d + "/o.json"
    json.dump({"meta": {}, "runs": runs}, open(M.RECORDS, "w"))
    return M.read()
def say(name, r):
    o = read(r); print("%-66s -> %s  %s" % (name, o["V-2"]["verdict"], {k: v for k, v in o["V-2"]["rows"].items() if v != "要件の内"}))
first = lambda row: next(k for k, fn, kw in M.jobs((row,)))
say("clean", runs_ok())
r = runs_ok(); r[first("W1")].update(steps=5); say("W1 steps 5 of 80", r)
r = runs_ok(); next(v for k, v in r.items() if k.startswith("W3") and "harmonic" in k).update(div_max=1.0); say("W3 divergence 1.0", r)
r = runs_ok(); r[first("W4")]["attempts"][0]["S2"]["div_max_t8"] = 1.0; say("W4 s2 divergence 1.0", r)
r = runs_ok(); del r[first("W4")]["attempts"][0]["S1"]["div_max_t8"]; say("W4 s1 divergence record absent", r)
for name, drop in (("steps_planned absent on W1, W2, W2a, W3", "steps_planned"), ("div_max absent on every W3 run", "div3"), ("records_complete absent on W4", "records_complete")):
    r = runs_ok()
    for k, v in r.items():
        if drop == "steps_planned": v.pop("steps_planned", None)
        if drop == "div3" and k.startswith("W3"): v.pop("div_max")
        if drop == "records_complete" and k.startswith("W4|"): v.pop("records_complete")
    say(name, r)
r = runs_ok()
for k, fn, kw in M.jobs(("W1",)):
    r[k].update(dev_max=5e-9, series=[(i / 80 * 2.7, 1e-11 if i < 58 else 5e-9) for i in range(80)])
say("W1 shows the #247-like behaviour (12.4: stop before W2)", r)
os.environ.pop("MAC_V2_Q6_OK"); say("no Q6 flag", runs_ok())
J = M.jobs(); J.sort(key=lambda j: -M._cost(j)); print("run order: first W1 job at position", next(i for i, j in enumerate(J) if j[0].startswith("W1")), "of", len(J), "| first W2 job at", next(i for i, j in enumerate(J) if j[0].startswith("W2|")))
os.environ["MAC_V2_Q6_OK"] = "1"
r = runs_ok(); r[first("W1")].update(blew="stopped"); say("W1 run diverged", r)
r = runs_ok(); r[first("W2")] = {"error": "OSError()"}; say("W2 job raised a tool error", r)
r = runs_ok(); del r[first("W1")]; say("W1 run absent", r)
# the run order and the gate: record which jobs would be started (no solver)
import json
J = M.jobs()
def started(runs_before, only):
    d = tempfile.mkdtemp(); M.RECORDS = d + "/r.json"
    json.dump({"meta": {}, "runs": runs_before}, open(M.RECORDS, "w"))
    log = []
    def fake(np_, todo, done):
        log.extend(j[0] for j in todo)
        for j in todo:
            done["runs"][j[0]] = trig.get(j[0], runs_ok().get(j[0], {"error": "x"}))
    M._pool = fake
    M.run(1, only)
    return log
T = 1 / 0.37
late = [(T * (i + 1) / 100, 5e-9 if (i + 1) / 100 > 0.72 else 1e-14) for i in range(100)]
trig = {k: dict(runs_ok()[k], series=late, dev_max=5e-9) for k, fn, kw in M.jobs(("W1",))}
for only, before, label in ((None, {}, "run (all), gate will trigger"), (None, trig, "run again after the gate triggered"), ("W2", {}, "run --only W2, no W1 yet"), ("W2", trig, "run --only W2 after the gate triggered"), ("W4", trig, "run --only W4 after the gate triggered")):
    log = started(before, only)
    print("%-44s started %d jobs; rows %s" % (label, len(log), sorted({k.split("|")[0] for k in log})))
os.environ["MAC_V2_Q6_OK"] = "1"
print("-- verdict order")
def gate_on(r):
    for k, fn, kw in M.jobs(("W1",)):
        r[k].update(dev_max=5e-9, series=late)
    return r
r = gate_on(runs_ok()); say("gate only (stop rows within)", r)
r = gate_on(runs_ok()); r[first("W2")].update(dev_max=2e-8); say("gate + W2 over the requirement", r)
r = gate_on(runs_ok()); r[first("W1")].update(blew="stopped"); say("gate + one W1 run diverged", r)
r = gate_on(runs_ok()); r[first("W4")].update(reading="伸びる"); say("gate + W4 grows", r)
r = gate_on(runs_ok()); r[first("W1")].update(dev_max=2e-8); say("gate + W1 over 1e-8", r)
