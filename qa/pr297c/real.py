"""E: PR 297 c848360 — s0t_wiring on REAL records (very short CPU runs): U and S0t as run_seeded makes them."""
import sys
sys.path.insert(0, ".")
from cases import r0_eval as E
from cases import r0_eval_seeded as S
conf = dict(E.DEFAULTS, name="e", conserving=True)
for name, fn, kw in (("R5", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=16, offset=0.3/16, t_end=0.1, samples=(0.1,))),
                     ("R6", "static_drop", dict(n=16, curvature="exact", offset=(0.3, 0.2), t_end=0.1))):
    def one(eps, ref, tol=None):
        p = S.Probe(eps, ref); E._PROBE["p"] = p
        try:
            out = E.run_one(conf, fn, dict(kw, **({"tolerance": tol} if tol else {})))
        finally:
            E._PROBE["p"] = None
        out["probe"] = p.summary((0.0, 0.1), ["speed"])
        return out, (p.first, p.first_um)
    U, first = one(0.0, None)
    t, _ = one(S.S0_EPS, first, S.RULE_E_TOL * conf["tolerance"])
    print(name, "U tolerance", U.get("tolerance"), "| S0t tolerance", t.get("tolerance"), "eps", t["probe"]["eps"], "seed", t["probe"]["seed"], "eps1 %.2g" % t["probe"]["eps1"], "| s0t_wiring:", S.s0t_wiring({"U": U}, t))
