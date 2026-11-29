"""E: PR 296 at 75562cb — a program error inside a real job of the scan (stage 1, N = 32, P2, m = 3, s = 0, recorded as
"does not grow"): the step raises MemoryError in S1 (and S2) only. usage: cwd = the PR tree."""
import json
from cases import r0_178_scan as Sc
from cases.r0_178_scan_read import job_class
from basilisk_cupy.time import basilisk_centered as bcm

j = next(j for j in Sc.jobs(1) if j["n"] == 32 and j["form"] == "P2" and j["m"] == 3 and j["s"] == 0.0)
rec0 = json.load(open("docs/figures/r0_178_scan_1.json"))["jobs"][Sc.key(j)]
print("recorded job: class", job_class(rec0)[0])
orig_start, orig_step = bcm.CenteredNS.start, bcm.CenteredNS.step
count = {"runs": 0, "steps": 0}
def start(self, *a, **k):
    count["runs"] += 1; count["steps"] = 0
    return orig_start(self, *a, **k)
def step(self, *a, **k):
    count["steps"] += 1
    if count["runs"] >= FIRST and count["steps"] > 20:      # every run after U: a program error, not a divergence
        raise EXC
    return orig_step(self, *a, **k)
from cases.r0_178_scan_read import read
doc = json.load(open("docs/figures/r0_178_scan_1.json"))
for label, first, exc in (("MemoryError in S1/S2", 2, MemoryError("injected")), ("ValueError in U", 1, ValueError("injected")),
                          ("the solver's step limit in S1/S2", 2, RuntimeError("step limit: the time step collapsed at t = 1 (injected)"))):
    FIRST, EXC = first, exc
    count.update(runs=0, steps=0)
    bcm.CenteredNS.start, bcm.CenteredNS.step = start, step
    rec = Sc.run_job(j)
    bcm.CenteredNS.start, bcm.CenteredNS.step = orig_start, orig_step
    cl, st = job_class(rec)
    runs = [("U", rec.get("U"))] + [(n, (rec.get("attempts") or [{}])[-1].get(n)) for n in ("S1", "S2")]
    res = read(1, dict(doc, jobs=dict(doc["jobs"], **{Sc.key(j): rec})))
    print("%-34s runs: %s" % (label, {n: ("error" if r.get("error") else "diverged" if r.get("diverged") else "ok") for n, r in runs if r}))
    print("%-34s class %r, state %s, breakdown %s | errored in read: %s | question1 N=32 P2: %s" % ("", cl, st.get("status"),
          (st.get("breakdown") or {}).get("class"), Sc.key(j) in res["errored"], res["question1"]["N=32 P2/P2x"][0].split(" (")[0]))
