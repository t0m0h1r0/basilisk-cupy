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
    if count["runs"] >= 2 and count["steps"] > 20:      # every run after U: a program error, not a divergence
        raise MemoryError("injected: out of memory")
    return orig_step(self, *a, **k)
bcm.CenteredNS.start, bcm.CenteredNS.step = start, step
rec = Sc.run_job(j)
bcm.CenteredNS.start, bcm.CenteredNS.step = orig_start, orig_step
cl, st = job_class(rec)
a = rec["attempts"][-1] if rec.get("attempts") else {}
for nm in ("S1", "S2"):
    r = a.get(nm)
    if r:
        print("  %s: failed=%r diverged=%s unconverged=%s" % (nm, r["failed"], bool(r.get("diverged")),
              any(v["unconverged"] for v in r["solves"].values())))
print("job with the program error: class %r, state %s, breakdown %s (%s)" % (
    cl, st.get("status"), (st.get("breakdown") or {}).get("class"), (st.get("breakdown") or {}).get("why")))
