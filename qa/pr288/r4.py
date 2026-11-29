"""E (QA) of PR #288 (a773be0): what row R4 (discrete divergence, every run of every row) reads for the new compound
records. A REAL compound run (small hydrostatic) and the PR's own judge. cwd = tree."""
import sys
sys.path.insert(0, ".")
if __name__ == "__main__":
    from cases import r0_eval as E
    from cases.r0_eval_judge import run_state
    conf = E.config("r0")
    kw = dict(row="R5", fn="hydrostatic", kw=dict(kind="smooth", theta_deg=0.0, gravity="reduced", n=16, offset=0.3 / 16, t_end=0.25, samples=(0.25,)),
              window=(0.0, 0.25), quantities=("speed",))
    rec = E.run_one(conf, "seeded", kw)
    print("top-level keys of a real compound record:", sorted(rec))
    runs = {"U": rec["U"], **{s: a[s] for a in rec["attempts"] for s in ("S1", "S2") if s in a}}
    print("divergence_max inside the sub-runs:", {k: "%.2g" % v["monitor"]["divergence_max"] for k, v in runs.items()})
    key = "R5z|16|face"
    print("run_state of the compound record:", run_state({key: rec}, key)[0])
    out = E.j_r4(conf, {key: rec}, False, [key])
    print("R4 on this one key:", out["status"], {k: m["status"] for k, m in out["measures"].items()})
    for s in ("S1",):                                    # a seeded run whose divergence breaks the level
        rec["attempts"][0][s]["monitor"]["divergence_max"] = 1.0
    out = E.j_r4(conf, {key: rec}, False, [key])
    print("R4 after setting S1's divergence_max = 1:", out["status"])
    jobs = [k for r, f in E.ROWS.items() if f for k, *_ in f(conf, False)]
    z = [k for k in jobs if k.split("|")[0] in ("R5z", "R6z", "R6zx")]
    print("compound keys in the full job list (all read by R4):", len(z))
    print("== the normalisation: the monitor divides h max|div u_f| by the run's first speed (uref)")
    mons, orig = [], E._summary
    def keep(m):
        mons.append([{k: v for k, v in x.items() if k in ("uref", "divergence_max")} for x in m]); return orig(m)
    E._summary = keep
    E.run_one(conf, "seeded", kw)
    for name, m in zip(("U", "S1", "S2"), mons):
        x = m[0]
        print("  %-3s uref = %.3g | normalised = %.3g | absolute h|div u_f| = %.3g" % (name, x["uref"], x["divergence_max"], x["divergence_max"] * x["uref"]))
