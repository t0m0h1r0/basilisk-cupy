"""E: issue 247, R4 — fault injection on current main: a divergent face velocity right after start() (t = 0) only.
design/168 R4 includes t = 0; the measure reads monitor.divergence_max. cwd = a checkout of main."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from cases import r0_eval as E
from cases.r0_eval_judge import JUDGE_VERSION
from basilisk_cupy.time import basilisk_centered as bc
orig = bc.CenteredNS.start
seen = {}
def start(self, *a, **k):
    r = orig(self, *a, **k)
    fx = list(self.uf.components)[0]
    fx[5, 5] = fx[5, 5] + 1e-2                      # one face: h div u_f = 1e-2 at t = 0
    f = [np.asarray(c) for c in self.uf.components]; nx, ny = self.grid.n
    seen["t0"] = float(np.abs((f[0][1:nx + 1, :] - f[0][:nx, :]) + (f[1][:, 1:ny + 1] - f[1][:, :ny])).max())
    return r
conf = E.config("r0")
key = "R6|r0|32|(0.0, 0.0)"
for label, patch in (("control", False), ("divergent faces at t = 0", True)):
    bc.CenteredNS.start = start if patch else orig
    out = E.run_one(conf, "static_drop", {"n": 32, "curvature": "exact", "offset": (0.0, 0.0)})
    bc.CenteredNS.start = orig
    rows = E.judge_rows(conf, ["R4"], {key: out}, True)
    m = rows["R4"]["measures"][key]
    print("%-26s t=0 h div u_f %s | monitor.divergence_max %.3g | R4 measure %s (value %.3g)" % (label, "%.3g" % seen["t0"] if patch else "-", out["monitor"]["divergence_max"], m["status"], m["value"]))
print("judge version", JUDGE_VERSION)
