import sys, os, json, gzip, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
import numpy as np
from prototypes.mac_v2 import v2main as M
from prototypes.mac_v2.seeded import reading_module
from prototypes.mac_v2.runs import series_of
if __name__ == "__main__":
    rec = json.loads(gzip.open("docs/figures/mac_v2_controls.json.gz").read())["runs"]
    with mp.get_context("spawn").Pool(2) as p:
        new = {r["key"]: r for r in p.map(M.run_one, M.jobs(("Q2b",)))}
    R = reading_module()
    for k, r in sorted(new.items()):
        old = rec[k]; a = r["attempts"][-1]; b = old["attempts"][-1]
        same = all(np.array_equal(np.array([x[1] for x in a[s]["series"]]), np.array([x[1] for x in b[s]["series"]])) for s in ("S1", "S2")) and r["n0"] == old["n0"]
        v, d = R.verdict(series_of(b["S1"]), series_of(b["S2"]), old["n0"], t_end=8.0)
        t, x1, _ = series_of(b["S1"])
        print(k, "re-run series bit-identical", same, "| E re-reading", v, "m1(s1) %.1e (30 n0 %.1e)" % (x1[t <= 1].max(), 30 * old["n0"]),
              "sigma %.3f %.3f" % (d["s1"]["sigma"], d["s2"]["sigma"]), "g %.2f %.2f" % (d["s1"]["g"], d["s2"]["g"]), "t0 %.1e" % b["S1"]["x_uniformity_t0"], "steps", b["S1"]["steps"], b["S1"]["steps_planned"])
