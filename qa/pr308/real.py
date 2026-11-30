"""E: PR 308 — the Ut comparison on REAL records (short CPU runs, R5 and R6): a seeded S0t, and an S0t whose seed was
NOT applied while its record claims eps0 (the case no record field could show before), against Ut and against U."""
import sys
sys.path.insert(0, ".")
from cases import r0_eval as E
from cases import r0_eval_seeded as S
conf = dict(E.DEFAULTS, name="e", conserving=True)
for name, fn, kw in (("R5 face", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=32, offset=0.0, t_end=0.05, samples=(0.05,))),
                     ("R5 0.3h", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=32, offset=0.3/32, t_end=0.05, samples=(0.05,))),
                     ("R6", "static_drop", dict(n=32, curvature="exact", offset=(0.3, 0.2), t_end=0.05))):
    def one(eps, ref, tol=None):
        p = S.Probe(eps, ref); E._PROBE["p"] = p
        try:
            out = E.run_one(conf, fn, dict(kw, **({"tolerance": tol} if tol else {})))
        finally:
            E._PROBE["p"] = None
        out["probe"] = p.summary((0.0, 0.05), ["speed"])
        return out, p
    tt = S.RULE_E_TOL * conf["tolerance"]
    U, pu = one(0.0, None)
    Ut, put = one(0.0, None, tt)
    Ut2, _ = one(0.0, (put.first, put.first_um, "Ut"), tt)                 # a second unperturbed run: determinism
    good, _ = one(S.S0_EPS, (put.first, put.first_um, "Ut"), tt)
    dead = dict(Ut2, probe=dict(Ut2["probe"], eps=S.S0_EPS, seed=S.SEED))  # seed not applied, record says it was
    vs_u = dict(good, probe=dict(good["probe"], eps1_ref="U"))
    rec = {"U": U, "Ut": Ut}
    print("%-8s seeded vs Ut: eps1 %.2g -> %s" % (name, good["probe"]["eps1"], S.s0t_wiring(rec, good)))
    print("         unapplied seed vs Ut: eps1 %.3g -> %s" % (dead["probe"]["eps1"], S.s0t_wiring(rec, dead)))
    print("         compared with U      -> %s | Ut absent -> %s" % (S.s0t_wiring(rec, vs_u), S.s0t_wiring({"U": U}, good)))
