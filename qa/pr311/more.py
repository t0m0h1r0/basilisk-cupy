"""E: PR 311 — the note's numbers, all tolerance stages, r0 vs r0-min, row-level FAIL marks, provenance fields."""
import json
D = {c: (json.load(open("docs/figures/v3_seeded_h_%s.json" % c)), json.load(open("docs/figures/r0_264_verify_%s.json" % c))) for c in ("r0", "r0-min")}
for cfg, (h, v) in D.items():
    stages = diff = 0
    for key, pl in v["placements"].items():
        cyc = lambda s: sum((s[r]["solves"].get(k) or {}).get("cycles_total", 0) for r in ("U", "S0") for k in ("pressure", "viscous"))
        for st in pl["T"]:
            stages += 1; diff += not (cyc(st) == cyc(pl["T0"]) and st["S0"]["probe"]["field_sha256"] == pl["T0"]["S0"]["probe"]["field_sha256"])
    n = sum(2 + 2 * len(p["T"]) + len(p["A"]) for p in v["placements"].values())
    print(cfg, "| T stages that differ from the baseline: %d / %d | runs in the verification file: %d | verify top keys %s | per-placement provenance fields: %s" % (
        diff, stages, n, list(v), sorted(k for k in next(iter(v["placements"].values())) if k in ("meta", "implementation", "commit", "environment"))))
    print("   R5 fail_measures:", h["rows"]["R5"].get("fail_measures"))
    for name, m in h["rows"]["R5"]["measures"].items():
        if name.startswith("placement|"):
            p = name.split("|", 1)[1]; r = h["runs"][p.replace("|", "z|", 1)]
            print("   %-14s m1U %.3g m1S0 %.3g eps_g %.3g eps_h %.3g | record %s" % (p[3:], r["U"]["probe"]["intervals"]["speed"][0], r["S0"]["probe"]["intervals"]["speed"][0], m["limit3_record"]["eps_rule_g"], m["limit3_record"]["eps_h_first"], {q: (x["m1_U"] == r["U"]["probe"]["intervals"][q][0], x["m1_S0"] == r["S0"]["probe"]["intervals"][q][0]) for q, x in m["limit3_record"]["quantities"].items()}))
    r = h["runs"]["R5z|32|centre"]; S0, S0t = r["S0"], r["S0t"]
    print("   R5 32 centre: S0 m1 %.3g entry %.3g | S0t intervals == S0: %s, field %s, iterations S0/S0t %s/%s, tolerance %s/%s | rule: %s" % (
        S0["probe"]["intervals"]["speed"][0], min(S0["probe"]["eps1_q"]["speed"], 1e-11), S0t["probe"]["intervals"]["speed"] == S0["probe"]["intervals"]["speed"],
        "absent" if "field_sha256" not in S0t["probe"] else S0t["probe"]["field_sha256"] == S0["probe"].get("field_sha256"),
        S0["solves"]["pressure"].get("cycles_total"), S0t["solves"]["pressure"].get("cycles_total"), S0.get("tolerance"), S0t.get("tolerance"),
        h["rows"]["R5"]["measures"]["placement|R5|32|centre"]["f2"]["quantities"]["speed"].get("note")))
p = D["r0"][1]["placements"]["R5z|64|centre"]; h = D["r0"][0]; r = h["runs"]["R5z|64|centre"]
rr = p["reading"]["per_quantity"]["speed"]["A"]
print("R5 64 centre rho:", ["%.3e" % x for x in rr["rows"][0]["rho"]], "band 3 m1 S0 = %.3e" % (3 * r["S0"]["probe"]["intervals"]["speed"][0]), "eps", r["attempts"][-1]["eps"], "seed", rr["rows"][0]["seed"])
print("   m_1: S1 %.4g, S(eps/10) %.4g, S0 %.4g, U %.4g" % (r["attempts"][-1]["S1"]["probe"]["intervals"]["speed"][0], p["A"][0]["S"]["probe"]["intervals"]["speed"][0], r["S0"]["probe"]["intervals"]["speed"][0], r["U"]["probe"]["intervals"]["speed"][0]))
same = all(D["r0"][1]["placements"][k]["reading"]["per_quantity"] == D["r0-min"][1]["placements"][k]["reading"]["per_quantity"] for k in D["r0"][1]["placements"] if k.startswith("R5"))
print("R5 verification readings identical r0 / r0-min:", same)
