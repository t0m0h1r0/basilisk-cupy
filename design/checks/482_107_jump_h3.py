"""#482 自選 順 107（順 106 の続き）：模型 (d) の、界面をまたぐ解の跳びの離散の誤り J の h³ の項と、h²・h³ を右辺で直した時の内部の次数。#518 の 70 節。門つき（`_template.entry7`）。
方式：CCD〔結合〕から導いた `T = I − (h²/24)D₂` を、随伴の対に（`482_101_adjoint_library.py` の `build` を呼ぶ。作用素は変えない）。模型・製造解は順 106 と同じ。

置く式（70.1 節の代数。**h³ の項は、順 106 の読む行の値を見た後に導いた**：その値との照らしは道具の行 T1〔後付けの照合〕、見込みは新しい位相・格子で）
   **J_Γ = (h²/2) B₂(a) [1/β] f(x_Γ) − (h³/3) B₃(a) [1/β] f′(x_Γ) + O(h⁴)**
   B₂(a) = a² − a + 1/6、B₃(a) = a (a − 1/2)(a − 1)、a：切られた区間の左の相の割合、[1/β] = 1/β_R − 1/β_L、f = (βu′)′。
   c = −Σ_Γ J_Γ ÷ Σ_g R_g。直し（右辺だけ）：切られた区間の勾配の式に γ_Γ = −J_Γ を足す（順 106 と同じ形。J に h³ の項も入れる）。
読み：内部＝両方の界面から物理の距離 1/16 より遠い節点。**解の定数は、内部の節点の平均で固定**（順 106 の読み直しで、全節点の平均を引くと h³ の定数が乗る候補が出た為：T2 で切り分ける）。
      際＝切られた区間から 10 節点以内。c＝切られた区間から 10 より遠い面の `F_h − F*` の平均。
格子：N = 176・336・496・656（N = 16 q′、q′ − 1 が 10 の倍数：a が 0.1 の倍数の位相は、位置も位相も全ての格子で同じ）。

道具の行（`--tools`）
  (T1) 後付けの照合：順 106 の位相 (0.2, 0.6)・(0.4, 0.8)・(0.8, 0.4)、比 10、N = 336 で、c_測 ÷ c_式（h³ の項つき）が 1 ± 0.005。
        （順 106 の読む行：h² の項だけの式との比は 1.013・0.976・0.970。h³ の項の見積もり 1 + 4.37/N・1 − 8.17/N・1 − 10.21/N。）
  (T2) 定数の取り方の切り分け（既知の答え：C の独立の確認 #518 の 7451741389「比 1 の内部は 4.0」）：比 1・位相 (0.4, 0.8)、内部の解の誤差の、
        最後の 2 対の傾きが、定数を内部の平均で固定した時 ≥ 3.5。全節点の平均で固定した時の値も印字する（3 に近ければ、候補のとおり）。
  (T5) 比べの成立：格子 4 つで、新しい位相 3 つの切片の集合が同じ。
  (S1 感度) h² の項だけを直した時の |c| の傾き（176 → 656）が 3.3 以下（位相 (0.3, 0.7)、比 10）：物差しが 3 次と 4 次を分ける。
  (F1 床) N = 656・比 1e3・h²・h³ を直した後：|c| と、内部の解の誤差が、右辺に丸めの大きさの乱れ（相対 1e-14）を入れた時の変化の 10 倍以上。
  (M0) 印字だけ：位相 (0.3, 0.7)・比 10・N = 176・336 の、直す前の c と式。

見込み：下の PRED（V1〜V3）。

実行の記録
  式と見込み V1〜V3 を固定した版 e68e210。
  道具の行（e68e210。`--tools`、約 40 秒）：全て当たり。
    (T1) c_測 ÷ c_式₃ = 1.0002・1.0004・1.0002（h² の項だけの式との比は 1.0133・0.9760・0.9698）
    (T2) 比 1 の内部：定数を内部の平均で固定 1.37e-05・2.98e-08・5.89e-09・1.93e-09（対ごと 9.48・4.16・4.00）｜全節点の平均 1.43e-05・9.91e-07・3.05e-07・1.31e-07（4.13・3.02・3.02）
    (T5) 切片の集合が 4 格子で同じ  (S1) h² だけ直した |c| の傾き 2.98  (F1) c = −2.648e-11（比 307）、内部の解の誤差 1.153e-09（比 462890）
  読む行（e68e210。`--read`、約 2 分）：見込み 3 本、外れ 1 本（V2）。`--ack … 1` を付けた（続けての外れではない）。
    V1 当たり：c_測 ÷ c_式₃（N = 176・336・496・656）＝ (0.3, 0.7) 1.0024・1.0004・1.0002・1.0001｜(0.5, 0.5) 1.0024・1.0005・1.0002・1.0001｜(0.1, 0.9) 1.0004・1.0002・1.0001・1.0001（比 10。比 1e3 も 4 桁目まで同じ）
    V2 外れ：直した後の |c| の傾き（176 → 656）＝ 4.53・4.42・**3.50**（比 10）、5.28・4.85・**3.20**（比 1e3）。線 ≥ 3.6。直した後 ÷ 直す前は 1e-4 以下（線の中）。
       位相 (0.1, 0.9)・比 10 の対ごとの傾きは 3.30・3.67・3.73。比 1e3・N = 656 の値は、3 組とも傾きの列からずれる（解き手の丸めの床の候補：確かめていない）。
    V3 当たり：直した後の内部の、最後の 2 対の傾き＝ 4.00・3.99｜4.00・4.00｜4.00・3.99（比 10）、4.10・4.82｜4.03・3.67｜3.58・5.85（比 1e3）。際 1.95〜2.00。
    値の表は #518 の 70 節。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry7, phases_match  # noqa: E402

_spec = importlib.util.spec_from_file_location("p101", os.path.join(_here, "482_101_adjoint_library.py"))
P101 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P101)
W = P101.W
GRIDS = (176, 336, 496, 656)
PH_NEW = ((0.3, 0.7), (0.5, 0.5), (0.1, 0.9))
PH_OLD = P101.PH
RATIOS = (10.0, 1e3)

TOOLS = {
    "T1": {"長さ": "N = 336（順 106 の読む行と同じ格子・位相・比）"},
    "T2": {"長さ": "N = 176〜656（内部の節点 132〜492。最も粗い格子で内部の端は界面から 11 節点）"},
    "T5": {"長さ": "読む行の格子 4 つ"},
    "S1 感度": {"長さ": "N = 176〜656（c は 1e-5〜1e-9）"},
    "F1 床": {"長さ": "N = 656、比 1e3（最も厳しい組）"},
    "M0": {"長さ": "N = 176・336（印字だけ）"},
}

_COMMON = {
    "時刻": "該当しない：静的な問題",
    "最小": "該当しない：数え上げの見込みではない（式の係数と次数の見込み）",
    "感度": "S1 感度",
}
PRED = {
    "V1 流束の定数 c は、h²・h³ の項の式に合う": dict(_COMMON, **{
        "線": "(d)、新しい位相 3 つ × 比 10・1e3（6 組）：|c_測 ÷ c_式₃ − 1| が、N = 336 で 0.02 以下、N = 656 で 0.01 以下。"
              "B₃ ≠ 0 の組（位相 (0.3, 0.7)・(0.1, 0.9)）では、どの格子でも |c_測 ÷ c_式₃ − 1| < |c_測 ÷ c_式₂ − 1|",
        "見積もり": "70.1 節の代数（定理 101-1 の (b)(c) を h³ まで）。残りは h² × (波数 6π)² の大きさ：N = 336 で (6π/336)² = 0.003 の数倍",
        "退化": "|ΣJ₂| が |J₂| の和の 1 % より小さい組は「読めない」",
        "床": 100,
    }),
    "V2 h²・h³ の両方を右辺で直すと、流束の定数は 4 次": dict(_COMMON, **{
        "線": "同 6 組：直した後の |c| の傾き（176 → 656）≥ 3.6、直した後 ÷ 直す前 ≤ 0.01（N = 656）",
        "見積もり": "J の h²・h³ の項が消え、h⁴ が残る。直す前は h²（順 106：1.93〜2.03）、h² だけ直すと h³（2.95〜3.01）",
        "退化": "直した後の |c| が床（F1）の 10 倍より小さい格子は除く",
        "床": 100,
    }),
    "V3 直した後、内部の解は 4 次、際は 2 次のまま": dict(_COMMON, **{
        "線": "同 6 組：内部（物理の距離、定数は内部の平均で固定）の解の誤差の、最後の 2 対（336 → 496、496 → 656）の傾きが両方 ≥ 3.5。際の傾き（176 → 656）が [1.65, 2.35]",
        "見積もり": "内部の誤差 = O(h⁴) + c ∫dx/β + ΣJ（69.1 節）。c・J が h⁴ なら、発散の側の次数（4）。際は、勾配の側の端の欠け（局所、h²）",
        "退化": "内部の誤差が床（F1）の 10 倍より小さい格子は除く（その時は、残った対で読む。対が無ければ「読めない」）",
        "床": 10,
    }),
}


def b2(a):
    return a * a - a + 1.0 / 6.0


def b3(a):
    return a * (a - 0.5) * (a - 1.0)


def jumps(n, ph, r, order):
    """(J₁, J₂)。Γ₁：左 β = 1・右 β = r。Γ₂：左 β = r・右 β = 1。order = 2：h² の項だけ。3：h³ の項も。"""
    g1, g2, a1, a2, x1, x2 = P101.geometry(n, ph)
    h = 1.0 / n
    f = lambda x: W * math.cos(W * x)                                     # noqa: E731
    fp = lambda x: -W * W * math.sin(W * x)                               # noqa: E731
    out = []
    for a, x, jb in ((a1, x1, 1.0 / r - 1.0), (a2, x2, 1.0 - 1.0 / r)):
        J = 0.5 * h * h * b2(a) * jb * f(x)
        if order >= 3:
            J -= (h ** 3 / 3.0) * b3(a) * jb * fp(x)
        out.append(J)
    return out


def c_formula(n, ph, r, order):
    g1, g2, a1, a2, x1, x2 = P101.geometry(n, ph)
    J1, J2 = jumps(n, ph, r, order)
    return -(J1 + J2) / ((x2 - x1) / r + 1.0 - (x2 - x1))


def c0_of(ph, r):
    g1, g2, a1, a2, x1, x2 = P101.geometry(GRIDS[0], ph)
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
    return -(ip / r - ip) / (Lp / r + Lm)


def run(n, ph, r, corr=0, const="inner", noise=0.0, seed=0):
    """corr：0（直さない）／2（h² の項）／3（h²・h³ の項）。const：解の定数の固定（"inner"：内部の節点の平均、"all"：全節点の平均）。"""
    L, b, T, info = P101.build(n, ph, r, "adjoint")
    g1, g2, a1, a2, x1, x2, beta, R = info
    h = 1.0 / n
    x, u, f = P101.exact(n, ph, r)
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    Gd = -Dm.T
    gam = np.zeros(n)
    rhs = f.copy()
    if corr:
        J1, J2 = jumps(n, ph, r, corr)
        gam[g1], gam[g2] = -J1, -J2
        rhs = rhs + (Dm @ T @ (b * (T.T @ gam))) / h
    if noise:
        rhs = rhs * (1.0 + noise * np.random.default_rng(seed).standard_normal(n))
    sol = np.linalg.lstsq(L, rhs - rhs.mean(), rcond=1e-13)[0]
    idx = np.arange(n)
    dph = np.minimum(np.abs(np.mod(x - x1 + 0.5, 1.0) - 0.5), np.abs(np.mod(x - x2 + 0.5, 1.0) - 0.5))
    inner = dph > 1.0 / 16.0
    e = sol - u
    e = e - (e[inner].mean() if const == "inner" else e.mean())
    us = np.abs(u - u.mean()).max()
    xm = (idx + 0.5) / n
    d = b * (T.T @ (Gd @ sol - gam)) - (np.sin(W * xm) + c0_of(ph, r))
    df = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
    nd = np.minimum(np.minimum(np.abs(idx - g1), np.abs(idx - g1 - 1)), np.minimum(np.abs(idx - g2), np.abs(idx - g2 - 1))) <= 10
    return dict(c=float(d[df > 10].mean()), near=float(np.abs(e[nd]).max() / us), inner=float(np.abs(e[inner]).max() / us), n_inner=int(inner.sum()))


def slope(v1, v2, n1, n2):
    if not (v1 > 0 and v2 > 0):
        return float("nan")
    return math.log(v1 / v2) / math.log(n2 / n1)


def pairs(v, grids=GRIDS):
    return [slope(v[i], v[i + 1], grids[i], grids[i + 1]) for i in range(len(v) - 1)]


def tools():
    ok = {}
    q = [run(336, ph, 10.0)["c"] / c_formula(336, ph, 10.0, 3) for ph in PH_OLD]
    q2 = [run(336, ph, 10.0)["c"] / c_formula(336, ph, 10.0, 2) for ph in PH_OLD]
    ok["T1"] = all(abs(v - 1.0) <= 0.005 for v in q)
    print("(T1) 後付けの照合（順 106 の位相、比 10、N = 336）：c_測 ÷ c_式₃ = %s（h² の項だけの式との比は %s）  %s"
          % ("・".join("%.4f" % v for v in q), "・".join("%.4f" % v for v in q2), "当たり" if ok["T1"] else "外れ"))
    ri = [run(N, PH_OLD[1], 1.0, const="inner")["inner"] for N in GRIDS]
    ra = [run(N, PH_OLD[1], 1.0, const="all")["inner"] for N in GRIDS]
    pi, pa = pairs(ri), pairs(ra)
    ok["T2"] = pi[1] >= 3.5 and pi[2] >= 3.5
    print("(T2) 比 1 の内部の解の誤差：定数を内部の平均で固定 %s（対ごとの傾き %s）｜全節点の平均で固定 %s（%s）  %s"
          % ("・".join("%.2e" % v for v in ri), "・".join("%.2f" % v for v in pi), "・".join("%.2e" % v for v in ra), "・".join("%.2f" % v for v in pa), "当たり" if ok["T2"] else "外れ"))
    t5 = all(phases_match(GRIDS, (1,), lambda N, ph=ph: [(5 + ph[0]) / 16.0, (11 + ph[1]) / 16.0], show=False) for ph in PH_NEW + PH_OLD[1:2])
    ok["T5"] = bool(t5)
    print("(T5) 比べの成立（切片の集合）：格子 %s で同じ %s  %s" % ("・".join(map(str, GRIDS)), t5, "当たり" if ok["T5"] else "外れ"))
    c2 = [abs(run(N, PH_NEW[0], 10.0, corr=2)["c"]) for N in GRIDS]
    s2 = slope(c2[0], c2[-1], GRIDS[0], GRIDS[-1])
    ok["S1 感度"] = s2 <= 3.3
    print("(S1 感度) h² の項だけを直した時の |c| %s（傾き %.2f）  %s" % ("・".join("%.3e" % v for v in c2), s2, "当たり" if ok["S1 感度"] else "外れ"))
    a, bq = run(656, PH_NEW[0], 1e3, corr=3), run(656, PH_NEW[0], 1e3, corr=3, noise=1e-14, seed=5)
    fc, fi = abs(a["c"]) / max(abs(a["c"] - bq["c"]), 1e-300), a["inner"] / max(abs(a["inner"] - bq["inner"]), 1e-300)
    ok["F1 床"] = fc >= 10 and fi >= 10
    print("(F1 床) N = 656・比 1e3・直した後：c = %.3e（乱れによる変化との比 %.0f）、内部の解の誤差 %.3e（比 %.0f）  %s" % (a["c"], fc, a["inner"], fi, "当たり" if ok["F1 床"] else "外れ"))
    for N in (176, 336):
        print("(M0) 位相 (0.3, 0.7)・比 10・N = %d：直す前の c = %.4e、式（h² だけ）%.4e、式（h³ も）%.4e" % (N, run(N, PH_NEW[0], 10.0)["c"], c_formula(N, PH_NEW[0], 10.0, 2), c_formula(N, PH_NEW[0], 10.0, 3)))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    hit = {"V1": True, "V2": True, "V3": True}
    for r in RATIOS:
        for ph in PH_NEW:
            base = [run(N, ph, r) for N in GRIDS]
            cor = [run(N, ph, r, corr=3) for N in GRIDS]
            f2 = [c_formula(N, ph, r, 2) for N in GRIDS]
            f3 = [c_formula(N, ph, r, 3) for N in GRIDS]
            q2 = [o["c"] / f for o, f in zip(base, f2)]
            q3 = [o["c"] / f for o, f in zip(base, f3)]
            J2 = jumps(GRIDS[1], ph, r, 2)
            degenerate = abs(J2[0] + J2[1]) < 0.01 * (abs(J2[0]) + abs(J2[1]))
            has3 = abs(b3(ph[0])) + abs(b3(ph[1])) > 1e-12
            ok1 = abs(q3[1] - 1) <= 0.02 and abs(q3[3] - 1) <= 0.01 and (not has3 or all(abs(a - 1) < abs(b_ - 1) for a, b_ in zip(q3, q2)))
            ok1 = ok1 or degenerate
            hit["V1"] &= ok1
            print("V1 比 %g 位相 %s：c_測 %s｜÷ 式₂ %s｜÷ 式₃ %s%s  %s" % (r, ph, "・".join("%.4e" % o["c"] for o in base), "・".join("%.4f" % v for v in q2),
                  "・".join("%.4f" % v for v in q3), "｜読めない（打ち消し）" if degenerate else "", "当たり" if ok1 else "外れ"))
            cc = [abs(o["c"]) for o in cor]
            s2 = slope(cc[0], cc[-1], GRIDS[0], GRIDS[-1])
            ok2 = s2 >= 3.6 and cc[-1] / abs(base[-1]["c"]) <= 0.01
            hit["V2"] &= ok2
            print("V2 比 %g 位相 %s：直した後の c %s（傾き %.2f、対ごと %s）｜直す前との比（N = 656）%.4f  %s"
                  % (r, ph, "・".join("%.3e" % o["c"] for o in cor), s2, "・".join("%.2f" % v for v in pairs(cc)), cc[-1] / abs(base[-1]["c"]), "当たり" if ok2 else "外れ"))
            pi = pairs([o["inner"] for o in cor])
            sn = slope(cor[0]["near"], cor[-1]["near"], GRIDS[0], GRIDS[-1])
            ok3 = pi[1] >= 3.5 and pi[2] >= 3.5 and 1.65 <= sn <= 2.35
            hit["V3"] &= ok3
            print("V3 比 %g 位相 %s：直した後の内部 %s（対ごとの傾き %s）｜直す前の内部 %s（%s）｜際 %s（傾き %.2f）  %s"
                  % (r, ph, "・".join("%.2e" % o["inner"] for o in cor), "・".join("%.2f" % v for v in pi), "・".join("%.2e" % o["inner"] for o in base),
                     "・".join("%.2f" % v for v in pairs([o["inner"] for o in base])), "・".join("%.2e" % o["near"] for o in cor), sn, "当たり" if ok3 else "外れ"))
    return {k: bool(hit[k.split()[0]]) for k in PRED}


if __name__ == "__main__":
    entry7(tools, main, {}, PRED, TOOLS, __file__)
