"""E: PR 297 — S0t's precondition (1) when the perturbation does NOT enter: with the real solver, the first-step
difference between U (tolerance 1e-10) and an unperturbed run at tolerance 1e-11, against the threshold 0.1 eps0."""
import sys
sys.path.insert(0, ".")
from cases import r0_eval as E
from cases import r0_eval_seeded as S
conf = dict(E.DEFAULTS, name="e", conserving=True)
for name, fn, kw in (("R5 face", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=32, offset=0.0, t_end=0.05, samples=(0.05,))),
                     ("R5 0.3h", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=32, offset=0.3/32, t_end=0.05, samples=(0.05,))),
                     ("R6", "static_drop", dict(n=32, curvature="exact", offset=(0.3, 0.2), t_end=0.05))):
    def run(ref, tol=None):
        p = S.Probe(0.0, ref); E._PROBE["p"] = p
        try:
            out = E.run_one(conf, fn, dict(kw, **({"tolerance": tol} if tol else {})))
        finally:
            E._PROBE["p"] = None
        return p, out
    u, _ = run(None)
    v, out = run((u.first, u.first_um), 1e-11)
    print("%-8s unperturbed S0t-like run: eps1 = %.3g (threshold 0.1 eps0 = 1e-13) -> precondition %s %s" % (
        name, v.eps1, "PASSES" if v.eps1 and v.eps1 >= 1e-13 else "stops", {k: round(x, 20) for k, x in v.eps1_q.items()}))
