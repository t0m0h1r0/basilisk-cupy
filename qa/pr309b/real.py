"""E: PR 309 dd05d83 — end to end on short REAL runs (CPU, n = 16): a version-h-like record by run_seeded, then the
additional verification and its reading."""
import sys
sys.path.insert(0, ".")
from cases import r0_eval as E, r0_eval_seeded as S, r0_264_verify as V
conf = dict(E.DEFAULTS, name="e", conserving=True)
for name, row, fn, kw, qs, aq in (("R5 face", "R5", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=16, offset=0.0, t_end=1.0, samples=(1.0,)), ["speed"], ["component"]),
                                  ("R5 0.3h", "R5", "hydrostatic", dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=16, offset=0.3 / 16, t_end=1.0, samples=(1.0,)), ["speed"], ["component"]),
                                  ("R6", "R6", "static_drop", dict(n=16, curvature="exact", offset=(0.3, 0.2), t_end=1.0), ["parasitic", "drift"], None)):
    rec = S.run_seeded(conf, row, fn, kw, (0.0, 1.0), qs, abs_quantities=aq, probe_s0=True, rule_e=True)
    st = S.seeded_state(rec)
    v = V.run_verification(conf, "k", rec)
    rd = V.read_placement(v, rec)
    print("%-8s version h state %-8s | record: %s" % (name, st["status"], rd["record"]))
    for q, x in rd["per_quantity"].items():
        T, A = x["T"], x["A"]
        print("   %-9s T %-16s %s | A %s %s" % (q, T["result"], str(T.get("why") or T.get("stopped") or "")[:70], A["result"], str(A.get("why") or "")[:50]))
    same = {q: v["T0"]["S0"]["probe"]["intervals"][q] == rec["S0"]["probe"]["intervals"][q] for q in qs}
    print("   stage 0 equals version h's S0 intervals:", same, "| iterations per stage:", [sum(((s[r].get("solves") or {}).get(k) or {}).get("cycles_total", 0) for r in ("U", "S0") for k in ("pressure", "viscous")) for s in [v["T0"]] + v["T"]])
