"""#180 stage 2 (the user's instruction 30-1/30-4): the validity table of the dossier gate -- "この道具が読めた実績".
Rows: (R1) the past V-5b / V-5c records in docs/figures (they carry no per-run dossier) -> must read 確かめられない;
(R2) the synthetic battery of tests/test_dossier.py (every clause, passing and failing) and its mechanical mutants;
(R3) the negative control: a ceil-dt group (the #498 end-time overshoot kind) of REAL y5 runs -> INVALID;
(R4) the positive: REAL y5 runs with n_steps (dt = T/n) -> OK; (R5) the positive: REAL Y0-11 (V-1) runs -> OK.
Writes docs/figures/dossier_table.json."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from prototypes import dossier as DS  # noqa: E402


def main():
    rows = []
    for f, key in (("v5b_p1b.json", "T2_P1b"), ("v5b_p1b.json", "T2_KA"), ("v5c_p1c_a.json", "A")):
        rec = json.load(open(os.path.join(ROOT, "docs", "figures", f)))[key]
        runs = rec.get("runs", {}) if isinstance(rec, dict) else {}
        group = [r.get("dossier") for r in runs.values()] if runs else [None]
        st = DS.check_dossier(group, {"t_end": 1.0}, {"free": ["dt", "steps"]})["status"]
        rows.append({"row": "R1 過去の記録 %s:%s" % (f, key), "expected": "確かめられない", "got": st})
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_dossier as TD
    fails = TD.battery(DS.check_dossier)
    n_ok = sum(1 for c in TD.cases() if c[4] == "OK")
    rows.append({"row": "R2 合成の %d 例（陽性 %d：dt だけ・CFL 固定の格子の組・表の組・rtol の内）" % (len(TD.cases()), n_ok),
                 "expected": "外れ 0", "got": "外れ %d %s" % (len(fails), fails)})
    sv = TD.survivors()
    rows.append({"row": "R2b 機械の変異 %d 件（check_dossier・_check_dossier・_same・_rel_ok・view の各比較の反転・真・偽、and/or、not）" % len(TD._sites()),
                 "expected": "外れ 0", "got": "外れ %d %s" % (len(sv), sv)})
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    with default_ka(), default_form("P1c"):
        r = [y5_run(n=8, translate=True, uniform_mu=True, n_steps=148 * 2 ** k, t_end_periods=1.0) for k in range(2)]
        c = [y5_run(n=8, translate=True, uniform_mu=True, dtn=0.125 / 32 / 2 ** k * 8) for k in range(2)]
    tg = {"t_end": r[0]["time_record"]["t_end_target"], "t_measure": r[0]["time_record"]["t_measure_target"]}
    plan = {"free": ["dt", "steps"], "relations": [DS.product("dt", "steps", tg["t_end"])],
            "required": {"scheme.integrator": "S1V3", "scheme.form": "P1c", "scheme.carry": "KA"}}
    cc = DS.check_dossier([x["dossier"] for x in c], tg, plan)
    rows.append({"row": "R3 陰性対照：本物の y5、ceil の dt（終わりの時刻の行き過ぎ）", "expected": "INVALID", "got": cc["status"],
                 "reasons": cc["reasons"]})
    rr = DS.check_dossier([x["dossier"] for x in r], tg, plan)
    rows.append({"row": "R4 陽性：本物の y5、dt = T/n", "expected": "OK", "got": rr["status"], "reasons": rr["reasons"],
                 "scheme": r[0]["dossier"]["scheme"]})
    from prototypes.mac_v3.y0 import y011_run
    T = 0.25
    y = [y011_run(T / (8 * 2 ** k), n=16, T=T, time_record=True)[2]["dossier"] for k in range(2)]
    ry = DS.check_dossier(y, {"t_end": T, "t_measure": []}, {"free": ["dt", "steps"], "relations": [DS.product("dt", "steps", T)]})
    rows.append({"row": "R5 陽性：本物の Y0-11（V-1 の配置、N = 16、dt = T/8・T/16）", "expected": "OK", "got": ry["status"],
                 "reasons": ry["reasons"], "scheme": y[0]["scheme"]})
    for x in rows:
        x["hit"] = (x["got"] == x["expected"]) or (x["expected"] == "外れ 0" and x["got"].startswith("外れ 0"))
        print("%s  %s：期待 %s、結果 %s" % ("当たり" if x["hit"] else "外れ", x["row"], x["expected"], x["got"]))
    json.dump({"rows": rows, "all_hit": all(x["hit"] for x in rows)},
              open(os.path.join(ROOT, "docs", "figures", "dossier_table.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
