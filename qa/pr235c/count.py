"""E (QA): the entry's solve record against an independent count. E counts at MGStats construction inside
linear.multigrid (every mg_solve builds one, whoever imported mg_solve). cwd = tree."""
import importlib, os, sys, warnings
sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from cases import r0_eval as E
mg = importlib.import_module("basilisk_cupy.linear.multigrid")
made = []
class Spy(mg.MGStats):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if "nrelax" in k: made.append(self)          # built inside mg_solve (not the empty placeholders)
mg.MGStats = Spy
C = E.config("r0"); B = E.config("basilisk")
cases = [(C, "layers", dict(kind="poiseuille", n=16, ratio=(1000.0, 55.0), position="centre", tolerance=1e-10, mu1=1.0, drive="force")),
         (C, "free_stream", dict(name="column", ratio=1e3, U=(1.0, 0.37), n=32, cfl=0.5, steps=20, mu=E.MU)),
         (C, "vortex", dict(n=32, t_end=0.1)), (C, "events", dict(case="tg", gap=1e-7, n=32)),
         (C, "hydrostatic", dict(kind="smooth", theta_deg=0.0, gravity="reduced", n=32, offset=0.01, t_end=0.2, samples=(0.2,))),
         (C, "static_drop", dict(n=32, curvature="numerical", t_end=0.05)),
         (C, "drop_translation", dict(n=32, U=(1.0, 0.37), mu=E.MU, periods=1)),
         (C, "shear_layer", dict(n=32, cfl=0.5, t_end=0.2, tolerance=1e-10)), (C, "capwave", dict(n=32, t_end=0.1)),
         (C, "bubble", dict(case=2, n=16, T=0.2, tolerance=1e-6)),
         (C, "oblique_shear", dict(n=(1, 1), boost=True, N=32, samples=(0.25,), tolerance=1e-10)),
         (C, "r1", dict(n=32, cfl=0.5, flow="mix", nu=0.01)), (B, "r1", dict(n=32, cfl=0.5, flow="tg", nu=0.01)),
         (C, "r1b", dict(n=16, nu=0.05)), (B, "static_drop", dict(n=32, curvature="numerical", t_end=0.05))]
bad = 0
for conf, fn, kw in cases:
    made.clear()
    o = E.run_one(conf, fn, kw)
    rec = o.get("solves") or {}
    n_e, u_e = len(made), sum(not s.resa <= s.tolerance for s in made)
    n_a = sum(v["solves"] for v in rec.values()); u_a = sum(v["unconverged"] for v in rec.values())
    ok = (n_e, u_e) == (n_a, u_a) and n_e > 0
    bad += not ok
    print("%-5s %-8s %-16s E: %5d solves %3d unconv | entry: %5d %3d (V %d, P %d) | state %s %s" % (
        "ok" if ok else "DIFF", conf["name"][:8], fn, n_e, u_e, n_a, u_a, rec.get("viscous", {}).get("solves", -1),
        rec.get("pressure", {}).get("solves", -1), E.run_state({"k": o}, "k", False)[0], o.get("error", "")[:60]))
print("mismatches:", bad)
