"""E: PR 311 — independent aggregation of the committed records (own code; no judge functions): limit (3) targets,
row / overall statuses, old vs new, F1 values, premises and readings of the 9.9.2 verification.
usage: cwd = PR tree; argv: dir with the version g records."""
import json, math, sys
G = sys.argv[1]
ORDER = ["INVALID", "MISSING", "NOT RUN", "FAIL", "PASS (limit 3)", "PASS"]
worst = lambda L: min(L, key=ORDER.index)
for cfg in ("r0", "r0-min"):
    h = json.load(open("docs/figures/v3_seeded_h_%s.json" % cfg)); g = json.load(open("%s/g_%s.json" % (G, cfg)))
    c = json.load(open("docs/figures/r0_264_compare_%s.json" % cfg)); v = json.load(open("docs/figures/r0_264_verify_%s.json" % cfg))
    print("=====", cfg, "| g judge", g["meta"]["judge_version"], "h judge", h["meta"]["judge_version"])
    targets, placements = [], {}
    for row in ("R5", "R6"):
        M = h["rows"][row]["measures"]
        stat = worst(m["status"] for m in M.values())
        print(" row %s: recorded %-15s own %-15s (version g: %s)" % (row, h["rows"][row]["status"], stat, g["rows"][row]["status"]))
        for name, m in M.items():
            if not name.startswith("placement|"):
                continue
            p = name.split("|", 1)[1]
            rec = h["runs"][p.replace("|", "z|", 1)]
            qs = rec["quantities"]
            tgt = [q for q in qs if rec["U"]["probe"]["intervals"][q][0] < rec["S0"]["probe"]["intervals"][q][0]]
            f2 = m["f2"]["status"]
            st = m["status"]
            gm = g["rows"][row]["measures"][name]
            placements[name] = (gm["status"], st, f2, tgt)
            if st == "PASS (limit 3)": targets.append(p)
            bad = (st == "PASS" and tgt) or (st == "PASS (limit 3)" and not tgt) or (st == "PASS (limit 3)" and not (m["f1"] == "PASS" and f2 == "PASS"))
            if bad: print("   MISMATCH", name, st, "targets", tgt, m["f1"], f2)
            comp = c["placements"][name]
            if comp["version_g"]["placement"] != gm["status"] or comp["section_9"]["placement"] != st: print("   compare MISMATCH", name, comp["version_g"]["placement"], gm["status"], comp["section_9"]["placement"], st)
            exp = "FAIL" if gm["status"] == "FAIL" else st
            if comp["placement_verdict"] != exp: print("   carried MISMATCH", name, comp["placement_verdict"], exp)
    ov = h["rows"]["_overall"]
    print(" overall: %s, pass_limit3_rows %s | limit (3) targets: %d" % (ov["status"], ov["pass_limit3_rows"], len(targets)))
    print(" placements g -> h:"); [print("   %-34s %-8s -> %-15s f2 %-8s targets %s" % (k.replace("placement|", ""), a, b, f, t)) for k, (a, b, f, t) in placements.items()]
    # F1 values bit-identical: the unperturbed (F1) runs of g and h
    diff = []
    for k, r in h["runs"].items():
        if k.startswith("R5|"):
            if (r.get("u_t1"), r.get("u_t20")) != (g["runs"][k].get("u_t1"), g["runs"][k].get("u_t20")): diff.append(k)
        elif k.startswith("R6|"):
            if any((r.get(q) or {}).get("late_max") != (g["runs"][k].get(q) or {}).get("late_max") for q in ("parasitic", "drift")): diff.append(k)
    print(" (F1) runs: %d compared, differing %s" % (sum(k.startswith(("R5|", "R6|")) for k in h["runs"]), diff))
    # unconverged / diverged / errors anywhere in the h compound records
    def walk(o, out):
        if isinstance(o, dict):
            if "unconverged" in o and "solves" in o and (o["unconverged"] or o.get("nonfinite")): out.append("unconverged")
            for k in ("error", "diverged", "failed"):
                if o.get(k): out.append(k)
            for x in o.values(): walk(x, out)
        elif isinstance(o, list):
            for x in o[:50]: walk(x, out)
    z = []; walk({k: r for k, r in h["runs"].items() if "z|" in k}, z); print(" bad marks in the seeded records:", sorted(set(z)), len(z))
    # ---- verification
    print(" verification: placements", len(v["placements"]), "== targets:", sorted(k.replace("z|", "|", 1) for k in v["placements"]) == sorted(targets), "| source", v.get("source"))
    tally = {}
    for key, pl in v["placements"].items():
        rec = h["runs"][key]; qs = rec["quantities"]; eps = rec["attempts"][-1]["eps"]
        res_q = []
        same_env = all(pl["T0"]["S0"]["probe"]["intervals"][q] == rec["S0"]["probe"]["intervals"][q] and pl["T0"]["U"]["probe"]["intervals"][q] == rec["U"]["probe"]["intervals"][q] for q in qs)
        probs = []
        def ok(run, seed):
            p = run["probe"]
            if run["completion"].get("nan") or not run["completion"].get("reached"): probs.append("window")
            if run.get("error") or run.get("diverged") or run.get("failed"): probs.append("run")
            if any(x["unconverged"] or x.get("nonfinite") for x in run["solves"].values()): probs.append("solves")
            if any(not math.isfinite(a) for q in qs for a in p["intervals"][q]): probs.append("finite")
            if seed and not (p["eps1"] and p["eps1"] >= 0.1 * seed and p["eps"] == seed and p["seed"] == 20261129): probs.append("seed %s eps1 %s" % (p["eps"], p["eps1"]))
        ok(pl["T0"]["U"], 0); ok(pl["T0"]["S0"], 1e-12); ok(pl["A_reference_U"], 0)
        seeds = []
        e = eps / 10
        while e >= max(10 * max(rec["n0"].values()), 1e-12) * (1 - 1e-12): seeds.append(e); e /= 10
        if [a["seed"] for a in pl["A"]] != seeds: probs.append("A seeds %s expected %s" % ([a["seed"] for a in pl["A"]], seeds))
        cyc = lambda s: sum((s[r]["solves"].get(k) or {}).get("cycles_total", 0) for r in ("U", "S0") for k in ("pressure", "viscous"))
        for q in qs:
            m_prev = rec["S0"]["probe"]["intervals"][q]; T = "T-midway"; nread = 0
            for st in pl["T"]:
                ok(st["U"], 0); ok(st["S0"], 1e-12)
                if abs(st["S0"]["tolerance"] - st["tol_scale"] * 1e-10) > 1e-6 * 1e-10: probs.append("tolerance %s" % st["S0"]["tolerance"])
                if cyc(st) == cyc(pl["T0"]) and st["S0"]["probe"]["field_sha256"] == pl["T0"]["S0"]["probe"]["field_sha256"]:
                    break
                nread += 1
                m, mu = st["S0"]["probe"]["intervals"][q], st["U"]["probe"]["intervals"][q]
                eh = min(st["S0"]["probe"]["eps1_q"][q], 1e-11); r = [max(eh, x) for x in mu]
                if all(m[k] <= 1.5 * r[k] for k in range(8)): T = "T-back"; break
                if any(m[k] > 1.5 * r[k] and m[k] > m_prev[k] / 3 for k in range(8)): T = "T-stays"; break
                m_prev = m
            if nread == 0: T = "could not verify"
            m0 = rec["S0"]["probe"]["intervals"][q]; s1 = rec["attempts"][-1]["S1"]["probe"]["intervals"][q]
            ratio, A = 0.0, "A-proportional" if pl["A"] else "could not verify"
            for a in pl["A"]:
                ok(a["S"], a["seed"])
                for k in range(8):
                    rho = a["S"]["probe"]["intervals"][q][k] - s1[k] * a["seed"] / eps
                    ratio = max(ratio, abs(rho) / (3 * m0[k]))
                    if abs(rho) > 3 * m0[k]: A = "A-off"
            rr = pl["reading"]["per_quantity"][q]
            if (rr["T"]["result"], rr["A"]["result"]) != (T, A): probs.append("reading %s: file %s/%s own %s/%s" % (q, rr["T"]["result"], rr["A"]["result"], T, A))
            res_q.append((T, A, ratio, nread))
        Ts, As = [x[0] for x in res_q], [x[1] for x in res_q]
        own = "suspected" if "T-stays" in Ts or "A-off" in As else "could not verify" if "could not verify" in Ts + As else "not found (bounded)" if "T-midway" in Ts else "not found by these two series"
        if probs: own_note = sorted(set(probs))
        tally[own] = tally.get(own, 0) + 1
        print("   %-24s file %-30s own %-30s %s | stage0 == version h: %s%s" % (key.replace("z|", "|"), pl["reading"]["record"], own,
              " ".join("%s/%s %.3f(n%d)" % x for x in [(t, a, r, n) for t, a, r, n in res_q]), same_env, "" if not probs else " | PROBLEMS " + str(sorted(set(probs))[:3])))
    print(" verification tally:", tally)
