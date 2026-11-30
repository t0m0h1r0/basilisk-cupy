"""E: PR 297 c09a672 — does tol_scale reach every multigrid solve of R5's hydrostatic and R6's static_drop? A very short
CPU run (2D, small n) through cases.r0_eval.run_one; every mg_solve's tolerance is collected."""
import sys, collections
sys.path.insert(0, ".")
from cases import r0_eval as E
import basilisk_cupy.linear.multigrid as mg
seen = collections.Counter()
import importlib
for modname, kind in E.SOLVE_SITES:
    mod = importlib.import_module(modname)
    def wrap(*a, _o=mod.mg_solve, _k=kind, **k):
        st = _o(*a, **k); seen[(_k, st.tolerance)] += 1; return st
    mod.mg_solve = wrap
conf = dict(E.DEFAULTS, name="e", conserving=True)
for name, fn, kw in (("R5 hydrostatic", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=16, offset=0.3/16, t_end=0.1, samples=(0.1,))),
                     ("R6 static_drop", "static_drop", dict(n=16, curvature="exact", offset=(0.3, 0.2), t_end=0.1))):
    for tol in (None, 1e-11):
        seen.clear()
        out = E.run_one(conf, fn, dict(kw, **({"tolerance": tol} if tol else {})))
        print(name, "tolerance kw", tol, "->", dict(seen), out.get("error", "")[:100], {k: v["max_cycles"] for k, v in out.get("solves", {}).items()})
