"""E (QA) of PR #288 (e630c62): U_ref as actually used (design/264 8.1) for real runs, and R4 on a real compound
record. cwd = tree."""
import sys
sys.path.insert(0, ".")
if __name__ == "__main__":
    from cases import r0_eval as E
    conf = E.config("r0")
    kw = dict(row="R5", fn="hydrostatic", kw=dict(kind="smooth", theta_deg=0.0, gravity="reduced", n=16, offset=0.3 / 16, t_end=0.25, samples=(0.25,)),
              window=(0.0, 0.25), quantities=("speed",), abs_quantities=("component",))
    rec = E.run_one(conf, "seeded", kw)
    from cases.r0_eval_seeded import sub_runs
    for name, r in sub_runs(rec):
        m = r["monitor"]
        print("seeded hydrostatic %-6s uref=%s (%s) | divergence_max=%.3g | absolute=%.3g" % (name, m["uref"], m["uref_source"], m["divergence_max"], m.get("divergence_abs_max", float("nan"))))
    out = E.j_r4(conf, {"R5z|16|face": rec}, False, ["R5z|16|face"])
    print("R4 on this real record:", out["status"], {k.split("|", 2)[2]: v["status"] for k, v in out["measures"].items()})
    rec["attempts"][0]["S1"]["monitor"]["divergence_max"] = 1e-6
    print("R4 after S1 divergence_max = 1e-6:", E.j_r4(conf, {"R5z|16|face": rec}, False, ["R5z|16|face"])["status"])
    for label, kwargs in (("static drop, 1e-12 perturbation (R7 / spread)", dict(n=16, curvature="numerical", perturb=1e-12, seed=1, t_end=0.05)),
                          ("static drop, unperturbed", dict(n=16, curvature="numerical", t_end=0.05))):
        r = E.run_one(conf, "static_drop", kwargs); m = r["monitor"]
        print("%-48s uref=%s (%s)" % (label, m["uref"], m["uref_source"]))
