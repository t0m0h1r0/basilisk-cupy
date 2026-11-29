"""E (QA) re-judgement of PR #235 at a1c5e5c. cwd = tree, PYTHONPATH=."""
import copy, importlib, json, math, os, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from cases import r0_eval as E
T = importlib.import_module("tests.test_r0_eval_judge")
CONF = E.config("r0")

def allruns(rows, conf=CONF):
    res = {}
    for r in rows:
        if E.ROWS.get(r):
            for key, c, fn, kw in E.ROWS[r](conf, False):
                res[key] = T.fake_run(key, kw)
    return res

def sec(s): print("\n=== " + s)

sec("1. unconverged solves (#168, #252): a REAL run through run_one, then the judge's run_state")
mg = importlib.import_module("basilisk_cupy.linear.viscosity")
orig, bad = mg.mg_solve, []
def count(*a, **k):
    s = orig(*a, **k); bad.append(not s.resa <= s.tolerance); return s
mg.mg_solve = count
out = E.run_one(CONF, "layers", dict(kind="poiseuille", n=16, ratio=(1000.0, 55.0), position="centre",
                                     tolerance=1e-10, mu1=1.0, drive="force"))
mg.mg_solve = orig
print("viscous solves above tolerance (counted by E):", sum(bad), "/", len(bad))
print("run_state:", E.run_state({"k": out}, "k", True)[0], "(None = usable for a PASS)")
print("solver keys recorded by the entry:", [k for k in out.get("monitor", {}) if any(s in k for s in ("mg", "resid", "iter", "conver"))])

sec("2. _overall with a subset of rows (--rows)")
for rows in (["R2"], ["R2", "A1"]):
    o = E.judge_rows(CONF, rows, allruns(rows), False)
    print("--rows", ",".join(rows), "->", {k: v["status"] for k, v in o.items()})

sec("3a. design/168 (#251): R1(b) must hold for BOTH CFL pairs; second pair made to fail (order 0)")
res = allruns(["R1"])
for k, v in res.items():
    if k.startswith("R1b|"):
        v["pairs"][1]["a1_max"] = 1.0; v["pairs"][1]["a1_rms"] = 1.0
o = E.judge_rows(CONF, ["R1"], res, False)
print("R1:", o["R1"]["status"], {k: m["status"] for k, m in o["R1"]["measures"].items() if k.startswith("b|")})
sec("3b. design/168 (#251): R4 needs R11 N = 32 at tolerance 1e-10")
js = [(k, kw.get("tolerance")) for k, c, fn, kw in E.r11_jobs(CONF, False) if kw.get("n") == 32]
print("R11 N=32 jobs (tolerances):", sorted({t for _, t in js}))
allr = list(E.ROWS)
o = E.judge_rows(CONF, allr, allruns(allr), False)
print("R4 on synthetic data with no such run:", o["R4"]["status"], "| R11 keys inside R4:", sum(k.startswith("R11") for k in o["R4"]["measures"]))

sec("4. R3 for the non-conserving (i): the drop in the vortex has no job")
b = E.config("basilisk")
res = allruns(["R2", "R3", "R8"], b)
o = E.judge_rows(b, ["R3"], res, False)["R3"]
print("R3 (basilisk):", o["status"], "| vortex measures:", [k for k in o["measures"] if "R3v" in k])

sec("5. R11 case 2: both comparison runs stopped early WITHOUT any divergence")
res = allruns(["R11"])
for k, v in res.items():
    if k.startswith(("R11|basilisk|2|", "R11|conserving-base|2|")):
        v["completion"] = dict(v["completion"], reached=False, nan=False)
o = E.judge_rows(CONF, ["R11"], res, False)["R11"]
print({k: m["status"] for k, m in o["measures"].items() if k.startswith("case2") and "umax" not in k})

sec("6. a FAIL hidden behind NOT RUN (held parts)")
res = allruns(["R5"])
for k in res: res[k]["u_t1"] = 1.0
o = E.judge_rows(CONF, ["R5"], res, False)["R5"]
print("R5 with every run failing the threshold:", o["status"])

sec("7. design file recorded by the entry vs main")
import subprocess
g = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
print("recorded:", E.metadata(CONF)["design"]["commit"][:7], "| origin/main:", g("log", "-1", "--format=%h", "origin/main", "--", "design/168_r0_tests.md"))

sec("8. static drop: drift / parasitic recomputed independently")
from cases import r0_parts as P
from basilisk_cupy.time.basilisk_centered import CenteredNS
from basilisk_cupy.interface import two_phase
reg, mine = [], []
init, step = two_phase.TwoPhase.__init__, CenteredNS.step
two_phase.TwoPhase.__init__ = lambda self, *a, **k: (init(self, *a, **k), reg.append(self))[0]
def st(self, *a, **k):
    r = step(self, *a, **k)
    f = np.asarray(reg[-1].f.interior); rho = f * (1.0 - 1e-3) + 1e-3          # D1: rho_lin (floor not reached)
    u = [np.asarray(c.interior) for c in self.u.components]
    U = [(rho * x).sum() / rho.sum() for x in u]
    mine.append((math.hypot(*U), float(np.hypot(u[0] - U[0], u[1] - U[1]).max())))
    return r
CenteredNS.step = st
conf = {"conserving": True, "fixes": True, "project_start": True, "face_density": "smooth"}
r = P.static_drop(n=32, offset=(0.3, 0.2), t_end=0.2, conf=conf)
CenteredNS.step, two_phase.TwoPhase.__init__ = step, init
a = np.array(mine)
print("drift max: entry %.15g E %.15g | parasitic max: entry %.15g E %.15g" % (r["drift"]["max"], a[:, 0].max(), r["parasitic"]["max"], a[:, 1].max()))
