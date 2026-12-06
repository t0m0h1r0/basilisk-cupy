"""#180 G2a (F 20:57 on #180, D's order 53): a DIAGNOSIS -- T2 (P1c with K-A, density ratio 1e3, time-aligned) with ONLY
the transport done as a product of fixed small steps h_fix = T / (148 * 64) (prototypes/mac_v3/substep_transport.py,
D's "KAf"); the coupled stages, the coefficients' times and the splitting unchanged. Fixed and pushed BEFORE the run;
run after C's OK and F's go.

Runs (v5c_t2_n128's, with the transport wrapped): Y5 moving, P1c, K-A, uniform viscosity, density ratio 1e3; dt =
  T / (148 2^k), k = 0..3 (64, 32, 16, 8 small transport steps per step), tol 1e-10; floors k = 3 at tol 1e-11;
  N = 32, 64. 10 runs. The KA1 reference (the prototype's one-call transport) is #499's T2 record
  (docs/figures/v5c_t2_rerun.json: the same N, dt, tol, code path; not run again).
Gate and tool rows: v5c_t2_n128's (read with n64 = "fresh"): (T1) DONE, end time T to 1e-12, samples aligned; (T4) each
  floor run with its group's k = 3 run; (T3) the dossier gate per region (the scheme read from the instance: the
  transport class "SubstepTransport", the same in every run of a group). Beside: (T5) the small transport steps taken
  per run = 148 * 64 * (number of steps / steps) -- every run 9472 (the product independent of dt).
Prediction (fixed before the run; D's model, #518 16, F 20:57): if the transport's one-step time error is the main
  source, the dt-direction ratio goes 2 -> 3..4 and the difference becomes 1/7 or less of KA1's. Otherwise: 読めない.
Reading (fixed; #493 5.4's words unchanged and recorded beside; the lines below are this diagnosis's):
  For 重い相の内部 and 帯 (the regions of D's prediction; 軽い相の内部 recorded beside), N = 32 and 64:
    q1: both dt-direction ratios d_0/d_1 and d_1/d_2 within [2.8, 4.6]; where d_2 is under 10 x the floor (the
        noise_floor of that region and N), d_0/d_1 alone within [2.8, 4.6] (C's important 1 on #525, before the run);
    q2: d_0(KAf) / d_0(KA1) <= 1/7 (d_0 = max |q_0 - q_1| on the region; KA1 from #499's record).
  Exhaustive, in order:
    (K-i)   a tool row false, or a region 領域が小さい                         -> "読めない：道具を先に"
    (K-ii)  q1 and q2 hold for both regions and both N                         -> "輸送の時間の誤差が主（出所は輸送）"
    (K-iii) q1 fails for both regions on both N and q2 fails for both too      -> "輸送ではない（比も差も変わらない）"
    (K-iv)  otherwise                                                          -> "読めない（領域・格子で割れる。表を併記）"
Usage: python -m prototypes.mac_v3.v5c_t2_kaf <outdir> <out.json> [<the KA1 record json>]
"""

from __future__ import annotations

import json
import os
import sys

from prototypes.mac_v3 import v5c_t2_n128 as M

NS = (32, 64)
T2 = 0.5747126436781609
H_FIX = T2 / (148 * 64)
LINE_RATIO = (2.8, 4.6)
LINE_DIFF = 1.0 / 7.0
FLOOR_MULT = 10.0                       # C on #525 (before the run): d_2 < 10 x floor -> q1 reads d_0/d_1 only
KEY_REGIONS = ("重い相の内部", "帯")
KA1_JSON = os.path.join("docs", "figures", "v5c_t2_rerun.json")


def _set():
    M.NS, M.RATIO = NS, None


def _do(a):
    from prototypes.mac_v3.substep_transport import SubstepTransport, substep_transport
    outdir, r = a
    side = os.path.join(outdir, M.R._name(r) + ".calls.json")
    SubstepTransport.TOTAL = 0
    with substep_transport(H_FIX):
        p = M._do(a)
    if not os.path.exists(side):
        json.dump({"transport_calls": SubstepTransport.TOTAL}, open(side, "w"))
    return p


def ka1_differences(path=KA1_JSON):
    d = json.load(open(path))["T2"]["regions"]
    return {reg: {str(n): r["differences"][i] for i, n in enumerate(NS)} for reg, r in d.items() if "differences" in r}


def questions(regs, ka1):
    out = {}
    for reg in M.REGIONS:
        r = regs.get(reg, {})
        if "differences" not in r:
            out[reg] = None
            continue
        row = {}
        for n in map(str, NS):
            d = r["differences"][n]
            rat = [d[0] / d[1] if d[1] > 0 else None, d[1] / d[2] if d[2] > 0 else None]
            fl = (r.get("floors") or {}).get(n)
            near_floor = fl is not None and d[2] < FLOOR_MULT * fl        # C on #525: d_1/d_2 is the floor's noise
            used = rat[:1] if near_floor else rat
            q1 = all(x is not None and LINE_RATIO[0] <= x <= LINE_RATIO[1] for x in used)
            k = (ka1.get(reg) or {}).get(n)
            dr = d[0] / k[0] if k and k[0] > 0 else None
            row[n] = {"dt_ratios": rat, "d2_under_10_floor": near_floor, "ratios_used": len(used), "q1": q1, "d0_over_ka1": dr, "q2": dr is not None and dr <= LINE_DIFF}
        out[reg] = row
    return out


def branch(q, tools_ok):
    if not tools_ok or any(q.get(reg) is None for reg in KEY_REGIONS):
        return "K-i", "読めない：道具を先に"
    cells = [q[reg][n] for reg in KEY_REGIONS for n in map(str, NS)]
    if all(c["q1"] and c["q2"] for c in cells):
        return "K-ii", "輸送の時間の誤差が主（出所は輸送）"
    if all((not c["q1"]) and (not c["q2"]) for c in cells):
        return "K-iii", "輸送ではない（比も差も変わらない）"
    return "K-iv", "読めない（領域・格子で割れる。表を併記）"


def read(outdir, ka1_path=KA1_JSON):
    res = M.read(outdir, outdir, "fresh")
    if "T2" not in res:
        res["kaf_branch"] = ("K-i", "読めない：本が欠けている")
        return res
    calls = {}
    for r in M.runs():
        side = os.path.join(outdir, M.R._name(r) + ".calls.json")
        calls[M.R._name(r)] = json.load(open(side))["transport_calls"] if os.path.exists(side) else None
    t5 = all(v == 148 * 64 for v in calls.values())
    res["tool"]["T5"] = {"ok": t5, "transport_calls": calls}
    q = questions(res["T2"]["regions"], ka1_differences(ka1_path))
    tools_ok = res["tool"]["T1"]["ok"] and res["tool"]["T4"]["ok"] and t5 and all(
        (res["T2"]["regions"][reg].get("gate") == "OK") for reg in KEY_REGIONS if "gate" in res["T2"]["regions"][reg])
    res["kaf"] = {"h_fix": H_FIX, "lines": {"ratio": LINE_RATIO, "diff": LINE_DIFF}, "questions": q}
    res["kaf_branch"] = branch(q, tools_ok)
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    _set()
    outdir, out = argv[0], argv[1]
    ka1 = argv[2] if len(argv) > 2 else KA1_JSON
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in M.runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4] / a[1][5] ** 0.01)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir, ka1)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"T2": (res.get("T2") or {}).get("word"), "branch": res.get("kaf_branch")},
                                   ensure_ascii=False, default=float), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
