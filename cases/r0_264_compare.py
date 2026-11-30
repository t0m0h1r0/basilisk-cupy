"""#264 design/264 9.7.7 "報告の形": the old (judge 2026-11-29g) and the new (2026-11-30h, section 9) results of R5 / R6
side by side, per placement. No new run; the version g record is read, never rewritten.

Per placement: version g (state, breakdown, n0, eps, g) | section 9 (the same + n0's parts, S0's m_k / n0, rules L
and G) | the placement's verdict with the carry-over of 9.7.7 (condition 6: a placement FAIL in version g stays FAIL;
the new state and breakdown are listed beside it). Also checks condition 3: U's (F1) values must agree between the
two records (U does not change in section 9); a difference is reported.

    python -m cases.r0_264_compare <version g JSON> <section 9 JSON> [out.json]
"""

from __future__ import annotations

import json
import sys


def _brief(rec, measure):
    from cases.r0_eval_seeded import seeded_state

    st = seeded_state(rec) if rec else {"status": "MISSING"}
    qs = st.get("quantities") or {}
    out = {"F2": st.get("status"), "why": st.get("why"), "placement": (measure or {}).get("status"),
           "F1": (measure or {}).get("f1"), "breakdown": ((measure or {}).get("breakdown") or {}).get("class"),
           "n0": (rec or {}).get("n0"), "n0_parts": (rec or {}).get("n0_parts"),
           "eps": [a["eps"] for a in (rec or {}).get("attempts") or []],
           "g": {q: (v.get("g_S1"), v.get("g_S2")) for q, v in qs.items()},
           "rule": {q: v.get("rule") for q, v in qs.items() if v.get("rule")},
           "S0_over_n0_max": {q: max(v["S0_over_n0"][1:]) for q, v in qs.items() if v.get("S0_over_n0")},
           "rule_E_path": {q: v.get("rule_E_path") for q, v in qs.items() if v.get("rule_E_path")}}
    return out


def pass_paths(rows):
    """#264 (B's recommendation): the PASS placements of the new procedure counted by rule E's path (E-1: S0 not
    raised; E-2: S0 rose and fell with the tolerance), so the PASS that rest on the limits are reported apart."""
    out = {}
    for name, v in rows.items():
        n = v["section_9"]
        if n["placement"] not in ("PASS", "PASS (limit 3)"):
            continue
        paths = sorted(set(n.get("rule_E_path", {}).values())) or ["no rule E"]
        key = ("PASS (limit 3): " if n["placement"] == "PASS (limit 3)" else "PASS: ") + " + ".join(paths)
        out.setdefault(key, []).append(name)
    return {k: {"count": len(v), "placements": v} for k, v in out.items()}


def check_pair(old, new):
    """E's minor 1 on PR #297: the same configuration, the old record of judge g and the new one of h."""
    if old.get("config", {}).get("name") != new.get("config", {}).get("name"):
        raise SystemExit("different configurations: %s / %s" % (old.get("config", {}).get("name"),
                                                                  new.get("config", {}).get("name")))
    vo, vn = (d.get("meta", {}).get("judge_version") for d in (old, new))
    if vo != "2026-11-29g" or vn == "2026-11-29g":
        raise SystemExit("expected the version g record first and a later one second: %s / %s" % (vo, vn))


def compare(old, new):
    rows = {}
    for row in ("R5", "R6"):
        names = list(dict.fromkeys(list((old["rows"].get(row) or {}).get("measures", {}))
                                   + list((new["rows"].get(row) or {}).get("measures", {}))))
        for name in names:                          # every placement of EITHER record (absent: MISSING)
            if not name.startswith("placement|"):
                continue
            m_new = (new["rows"].get(row) or {}).get("measures", {}).get(name)
            k = name.split("|", 1)[1]
            z = k.replace("|", "z|", 1)
            m_old = (old["rows"].get(row) or {}).get("measures", {}).get(name)
            o, n = _brief(old["runs"].get(z), m_old), _brief(new["runs"].get(z), m_new)
            if m_new is None:
                n["placement"] = "MISSING"
            if m_old is None:
                o["placement"] = "MISSING"
            carried = "FAIL" if o["placement"] == "FAIL" else n["placement"]       # condition 6
            u_old, u_new = (old["runs"].get(k) or {}), (new["runs"].get(k) or {})
            same_u = {q: u_old.get(q) == u_new.get(q) for q in ("u_t1", "u_t20")} if row == "R5" else \
                {q: (u_old.get(q) or {}).get("late_max") == (u_new.get(q) or {}).get("late_max")
                 for q in ("parasitic", "drift")}
            rows[name] = {"version_g": o, "section_9": n, "placement_verdict": carried,
                          "carried_over_fail": o["placement"] == "FAIL", "F1_values_identical": same_u}
    return rows


def main():
    from cases.r0_eval import load_json

    old, new = (load_json(p) for p in sys.argv[1:3])
    check_pair(old, new)
    res = {"version_g": {"judge": old["meta"].get("judge_version"), "commit": old["meta"]["implementation"]},
           "section_9": {"judge": new["meta"].get("judge_version"), "commit": new["meta"]["implementation"]},
           "placements": compare(old, new)}
    res["pass_by_rule_E_path"] = pass_paths(res["placements"])
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    for k, v in res["placements"].items():
        o, n = v["version_g"], v["section_9"]
        print("%-28s g: %-7s %-3s eps %-22s | 9: %-7s %-3s eps %-22s rule %s S0/n0 %s | verdict %s%s F1 same %s" % (
            k, o["placement"], o["breakdown"], ["%.1e" % e for e in o["eps"]], n["placement"], n["breakdown"],
            ["%.1e" % e for e in n["eps"]], n["rule"] or "-", {q: "%.1f" % x for q, x in n["S0_over_n0_max"].items()},
            v["placement_verdict"], " (carried)" if v["carried_over_fail"] else "", all(v["F1_values_identical"].values())))
    for k, v in res["pass_by_rule_E_path"].items():
        print("PASS by rule E's path: %-40s %d" % (k, v["count"]))


if __name__ == "__main__":
    main()
