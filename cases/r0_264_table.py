"""#264 (F, the user's instruction 12): the per-placement columns of "what R0-S still needs" (one table): R5 / R6, per
configuration, the version g and version h states and values, the limit (3) mark and the 9.9.2 verification's record.
The causes (D) and the summary (F) are not filled here. No new run; the records are read, never rewritten.

    python -m cases.r0_264_table <g r0> <h r0> <verify r0> [<g r0-min> <h r0-min> <verify r0-min>]
        -> docs/figures/r0_264_table.json and .md
"""

from __future__ import annotations

import json
import os
import sys


def _f(v, fmt="%.2e"):
    return fmt % v if isinstance(v, (int, float)) and not isinstance(v, bool) else ("—" if v is None else str(v))


def rows(g, h, ver):
    from cases.r0_eval_seeded import seeded_state

    out = []
    for row in ("R5", "R6"):
        names = [n for n in (h["rows"].get(row) or {}).get("measures", {}) if n.startswith("placement|")]
        for n in names:
            k = n.split("|", 1)[1]
            z = k.replace("|", "z|", 1)
            mg = (g["rows"].get(row) or {}).get("measures", {}).get(n) or {}
            mh = h["rows"][row]["measures"][n]
            rh = h["runs"].get(z) or {}
            st = seeded_state(rh)
            qs = st.get("quantities") or {}
            v = (ver.get("placements") or {}).get(z) or {}
            out.append({
                "row": row, "configuration": h["config"]["name"], "placement": k,
                "g_status": mg.get("status"), "h_status": mh.get("status"),
                "F1": mh.get("f1"), "F1_value": mh.get("value"),
                "F2_h": (mh.get("f2") or {}).get("status"), "F2_why": (mh.get("f2") or {}).get("why"),
                "breakdown_h": (mh.get("breakdown") or {}).get("class"),
                "limit3": mh.get("status") == "PASS (limit 3)", "limit3_quantities": mh.get("limit3_quantities"),
                "n0": rh.get("n0"), "n0_parts": rh.get("n0_parts"),
                "eps": [a["eps"] for a in rh.get("attempts") or []],
                "g_h": {q: (x.get("g_S1"), x.get("g_S2")) for q, x in qs.items()},
                "rule": {q: x.get("rule") for q, x in qs.items() if x.get("rule")},
                "rule_E_path": {q: x.get("rule_E_path") for q, x in qs.items() if x.get("rule_E_path")},
                "verification": ((v.get("reading") or {}).get("record")) if mh.get("status") == "PASS (limit 3)" else None,
                "verification_detail": {q: (x["T"]["result"], x["A"]["result"])
                                        for q, x in ((v.get("reading") or {}).get("per_quantity") or {}).items()},
            })
    return out


def markdown(R):
    head = ("| 行 | 構成 | 配置 | 版 g | 版 h | (F1) | (F2)〔版 h〕 | 内訳 | 限界 (3) | 追加の検証 | n₀ | ε（版 h、試行ごと：最後が判定） | g（S₁, S₂） | 規則・経路 |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    lines = []
    for r in R:
        n0 = ", ".join("%s %s" % (q, _f(v)) for q, v in (r["n0"] or {}).items())
        g = ", ".join("%s %s/%s" % (q, _f(a, "%.2f"), _f(b, "%.2f")) for q, (a, b) in (r["g_h"] or {}).items())
        rp = ", ".join("%s %s" % (q, v) for q, v in {**r["rule"], **r["rule_E_path"]}.items()) or "—"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["row"], r["configuration"], r["placement"].split("|", 1)[-1] if r["row"] == "R6" else r["placement"],
            r["g_status"], r["h_status"], r["F1"], r["F2_h"], r["breakdown_h"] or "—",
            "対象" if r["limit3"] else "—", r["verification"] or "—", n0 or "—",
            ", ".join(_f(e) for e in r["eps"]) or "—", g or "—", rp))
    return head + "\n".join(lines) + "\n"


def main():
    a = sys.argv[1:]
    R = []
    for i in range(0, len(a), 3):
        g, h, v = (json.load(open(p)) for p in a[i:i + 3])
        R += rows(g, h, v)
    with open(os.path.join("docs", "figures", "r0_264_table.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    md = markdown(R)
    with open(os.path.join("docs", "figures", "r0_264_table.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
