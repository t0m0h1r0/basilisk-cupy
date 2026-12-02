"""#180 (the user's caution 28 item 2, F 7347126088): the machine check of the end-time mismatch -- for every result that
read a time order, per run: the steps (by the SAME rule the script uses) x dt against the target end time and the
intermediate measurement times. No new run: the steps are computed from each script's parameters (the rule and the dt
list quoted from the code, with file:line). Output: a JSON and a table (note 166).
How the scripts were found (recorded): grep over prototypes/, cases/, design/checks/ for "_nsteps(", "math.ceil(",
"int(round(T", "int(round(t", "np.ceil(" (the step-count rules), then the result list of F's comment (V-1, V-1b, G1
#469 and its diagnoses, V-5b #472, P1c #495, C's u~_c diagnosis, G2a D0-D2 #496, #420's split #431 / #433, V-3 stage 1's
time rows) mapped to the scripts below.
"""

from __future__ import annotations

import json
import math
import sys


def nsteps(t_end, dt):                                   # prototypes/mac_v2/runs2.py:24 (_nsteps): ceil, a 1e-9 snap
    x = t_end / dt
    k = round(x)
    return int(k) if abs(x - k) <= 1e-9 * max(1.0, abs(x)) else int(math.ceil(x))


def rnd(t_end, dt):                                      # int(round(T / dt))
    return int(round(t_end / dt))


def y5_period(uniform=False, still=False):
    from cases.r0_shear import MU, RHO, Shear
    mu = (MU[0], MU[0]) if uniform else MU
    return Shear(n=(1, 2), U=(0.0, 0.0) if still else (1.0, 0.37), rho=RHO, mu=mu).period()


def item(name, where, rule, T, dts, samples=()):
    rows, worst = [], 0.0
    f = nsteps if rule == "ceil" else rnd
    for dt in dts:
        r = {"dt": dt}
        for t in (T,) + tuple(samples):
            s = f(t, dt)
            e = abs(s * dt - t)
            r["t=%.6g" % t] = {"steps": s, "offset": e}
            worst = max(worst, e)
        rows.append(r)
    return {"result": name, "where": where, "rule": rule, "T": T, "worst_offset": worst,
            "affected": bool(worst > 1e-12), "runs": rows}


def main(out):
    T5 = y5_period(False)
    T5u = y5_period(True)
    T5s = y5_period(False, True)                         # the still runs' period (U = 0) differs
    items = [
        item("V-1（C：mix）", "prototypes/mac_v1/controls.py:42, 133-134", "round", 0.5,
             [1.0 / 2 ** k for k in range(9, 14)], (0.125, 0.25)),
        item("V-1（D：E-6 の箱）", "prototypes/mac_v1/controls.py:43, 133-134", "round", 1.0,
             [1.0 / 2 ** k for k in range(10, 15)], (0.5,)),
        item("V-1（Dp）", "prototypes/mac_v1/controls.py:44, 133-134", "round", 1.0,
             [1.0 / 2 ** k for k in range(9, 14)], (0.5,)),
        item("V-1 の読み直し（D の模型）", "design/checks/319_v1_reading.py:151, 163", "round", 0.5,
             [1.0 / 512 / 2 ** k for k in range(5)], (0.25,)),
        item("V-1b（D の模型）", "design/checks/319_v1b_model.py:165", "round", 0.5,
             [1.0 / 2 ** k for k in range(10, 15)]),
        item("#420 の切り分け（dt19：#431・#433）", "prototypes/mac_v3/dt19.py:37, 66", "round", 0.125,
             [0.125 / 64 / 2 ** k for k in range(4)]),
        item("Y0-11（時間 2 次の道具）", "prototypes/mac_v3/y0.py:407, 419", "round", 0.25,
             [0.25 / 2 ** k for k in range(4, 9)]),
        item("V-5b・P1c の T1、#452（k04b2）・E1 の前提（e1pre）・掃過の順・差し替え", "prototypes/mac_v3/y0.py:407（y011_run）",
             "round", 0.25, [0.25 / 64 / 2 ** k for k in range(5)]),
        item("V-5b・P1c の T2（Y5、粘度一様）", "prototypes/mac_v3/stage1.py:421-422（y5_run、_nsteps）", "ceil", T5u,
             [0.125 / 32 / 2 ** k for k in range(5)], (T5u / 4, T5u / 2)),
        item("V-5b・P1c の T3・T3 の直し・G2a の D0〜D2（Y5、粘度比 55）", "prototypes/mac_v3/stage1.py:421-422", "ceil", T5,
             [0.125 / 32 / 2 ** k for k in range(5)] + [0.125 / 64 / 2 ** k for k in range(4)], (T5 / 4, T5 / 2)),
        item("V-3 の段 1 の時間の行（Y5、静止、ΔtN = 0.125〜0.015625、N = 32）", "prototypes/mac_v3/stage1.py:421-422", "ceil", T5s,
             [d / 32 for d in (0.125, 0.0625, 0.03125, 0.015625)], (T5s / 4, T5s / 2)),
    ]
    G1 = {"result": "G1 の正式の検証（#469）と診断（#462・#464・#467、walls*・formal*）", "where":
          "prototypes/g1/periodic.py:run、walls*.py:run、formal.py:run_P / run_W（dt = T_END / steps）", "rule": "divide",
          "T": 0.5, "worst_offset": 0.0, "affected": False,
          "runs": "dt = T_END / steps：終わりは定義で T（丸めだけ）。途中の測定の時刻は無い"}
    C = item("C の ũ_c の診断（#472 の C のコメント。C の 2026-12-02 の答え：y011_run、T = 0.25、dt = T/64/2^k）",
             "C の台本（main に無い）：prototypes/mac_v3/y0.py:407（y011_run）", "round", 0.25,
             [0.25 / 64 / 2 ** k for k in range(4)])
    D1 = [
        item("D：179_band_cut_1d（Δt = C h、C = 0.5、T = 0.5、N = 64〜512）", "design/checks/179_band_cut_1d.py:24-25", "round",
             0.5, [0.5 / n for n in (64, 128, 256, 512)]),
        item("D：180_v5_transport（T = 0.25、Δt₀ = 1/256 から半分ずつ）", "design/checks/180_v5_transport.py:549-554, 664", "round",
             0.25, [1.0 / 256 / 2 ** k for k in range(4)]),
        {"result": "D：180_s1_transport・180_v5b_*（S1〜S3・(L)・粘度の跳び・段の時刻）・180_g2b_moving_coefficient",
         "where": "180_s1_transport.py:18-19（C = T/(steps h)）、180_v5b_time_form.py:245-246 ほか（steps = 128·2^k、C = T n/steps）、"
                  "180_g2b_moving_coefficient.py:61-62（tau = T_/steps）", "rule": "divide", "worst_offset": 0.0,
         "affected": False, "runs": "ステップ数を先に決めて Δt（または C）を割り算で作る：終わりは定義で T"},
        {"result": "D：343_h1_*（空間の次数だけを読む）", "where": "343_h1_candidate2.py:128-140（run：travel = steps C h）",
         "rule": "space only", "worst_offset": None, "affected": False,
         "runs": "N ごとに終わりの時刻は違うが、各本の実際の時刻（travel）の厳密解と比べるので、時刻のずれは誤差に入らない。時間の次数は読まない"},
    ]
    res = {"items": items + [G1, C] + D1, "Y5_period": {"T3（粘度比 55、並進あり）": T5, "T2（粘度一様、並進あり）": T5u, "静止（粘度比 55）": T5s}}
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1, default=float)
    for it in items + [G1, C] + D1:
        print("%-60s %-10s worst %s affected %s" % (it["result"][:60], it["rule"], it.get("worst_offset"), it["affected"]))


if __name__ == "__main__":
    main(sys.argv[1])
