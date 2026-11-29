import json, numpy as np, sys
import cases.r0t_v0_2 as m
m.STEADY = float(sys.argv[1])
from multiprocessing import get_context
def job(a):
    import cases.r0t_v0_2 as mm; mm.STEADY = float(sys.argv[1])
    return mm.cavity(a, 0.1, 32, 0.5)
if __name__ == "__main__":
    with get_context("spawn").Pool(2) as p: R = p.map(job, ["current", "coupled"])
    a, b = np.array(R[0]["u"])[0], np.array(R[1]["u"])[0]
    print("steady", sys.argv[1], "steps", R[0]["steps"], R[1]["steps"], "rates %.1e %.1e" % (R[0]["steady_rate"], R[1]["steady_rate"]), "max diff %.2e" % np.abs(a - b).max())
    json.dump(R, open("docs/figures/r0t_v0_2_zero_check.json", "w"), default=float)
