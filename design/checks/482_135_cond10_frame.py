"""#482 順 135（B 7480853909、#145 の B 7480842399 の 3。行：G6。段 1b の読みの前に）：条件 10 の読みの枠 ―― 2 次元で純相の内部の高次が落ちる時の、構造の妨げの候補と、
段 1b の記録のどの行で見分けるか。#518 の 98 節。門つき（`_template.entry10`）。
**方式（同一性）**：案 A′ の段 1b の形（A の `prototypes/cutcell2d`：切られたセルの帯は、相ごとの部分セルの 2 次の形で **CCD ではなく、CCD から導いた作用素でもない**。純相の内部は、
CCD の結合の系の 2 階の作用素から導いた `T = I − (h²/24)D₂` を、線ごとの随伴の対に使う形）。問題は、スカラーの拡散（圧力の射影ではない）。静的・輸送なし。
この台本は、**A の試作を呼ぶだけ**（`prototypes/` は書き換えない）。**段 1b の本の記録（`docs/figures/cutcell2d_stage1b*.json`）は、読んでいない**（D は、判定の済んだ値だけを解釈する）。
流すのは、段 1b の読む格子（N = 144・272・400・528）より小さい、D の最小の組（N = 48・80・112）だけ。
枠の中身（98 節）：内部（線ごとの `T`）の誤差は、(S1) 帯の解の誤差（2 次の形）の、内部への広がり、(S2) 右辺の総和が 0 でない分を引く事で入る、一様な湧き出し、
  (S3) 塊の縁の面で、点の値の収支（内部）と積分の収支（帯）が、同じ面の量を共有する事の食い違い（密度 `(h²/24)∂_n f` の単層）、(S4) 有限の精度、の和。
  製造解（A の `Exact`：`u = V(s) cos(2πw)`）では、`f` は界面で跳ぶが、**`∂_n f` は界面で連続**（`βV′` が連続なので）：(S2)・(S3) の h² の主な項は、帯の両側で打ち消す（道具の行 K1・K4）。
道具の行（`--tools`）
  (K1) 製造解の右辺の、界面での跳び：`f` は跳ぶ（比 10 で、相対 0.05 以上）、**法線の微分 `∂_s f` は連続**（片側の差分の差 ÷ 大きさ ≤ 1e-3）。
  (K2) 領域の既知の答え：界面までの距離の最大は `0.25 ÷ |(p, q)|`（(1, 2) で 0.1118、(1, 0) で 0.25）。＝ **E の読みの「遠」（距離 > 1/4）に入る部分セルの数**を印字する（N = 144・位相 1/4）。
  (K3 感度) 物差しが 4 次と 2 次を見分ける：A の道具の行 T1（界面なし）を呼ぶ：(M) の傾きが 3.8 以上、(C1) が [1.8, 2.2]。
  (K4) 離散の Gauss の式：`Σ 右辺(段 1b) = −(h²/24) Σ_{切られていないセル} Δf(x_c)|セル| + O(h⁴)`。左辺と右辺の主な項を、N = 48・80（(1, 2)・位相 1/4・比 10）で並べる：
       相対の差 ≤ 0.2、または両方が `1e-12 × Σ|右辺|` 以下（丸め）。`Δf` は、相の中の 5 点の差分。
  (M0) 最小の組（印字）：(1, 2)・位相 1/4・比 1・10、N = 48・80。`|Σ 右辺| ÷ Σ|右辺|`、(M)・(C1)・(C0) の [際セル]・[近傍]・[内部] の誤差と傾き、(M) の誤差の、界面からの距離ごとの最大。
見込み：下の PRED。**段 1（このコミット）は、式の見込み Z0 だけ。数の見込み（N = 112 の読み）は、M0 の後に、段 2 で足して固定する。**
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

from prototypes.cutcell2d import model as Mo  # noqa: E402
from prototypes.cutcell2d import stage1 as S1  # noqa: E402
from prototypes.cutcell2d import stage1b as SB  # noqa: E402

TY = "案 A′ の段 1b の形（切られたセルの帯〔2 次・CCD ではない〕＋ 内部の線ごとの `T`）の、D の最小の組"
FIX = {"問題": "スカラーの拡散（圧力の射影ではない）・静的・輸送なし", "製造解": "A の `Exact`（`u = V(s) cos(2πw)`）", "界面": "直線・周期（1 つの箱に複数本）", "γ": "1/(2β)（段 1 のまま）",
       "右辺": "段 1b の右辺（切られていないセルは中心の点の値、部分セルは積分）"}

TOOLS = {
    "K1": {"長さ": "該当しない：製造解の式（界面の 1 点）"},
    "K2": {"長さ": "N = 144（格子の作りだけ。解かない）"},
    "K3 感度": {"長さ": "N = 16・24・32・48（A の道具の行 T1）"},
    "K4": {"長さ": "N = 48・80（右辺だけ。解かない）"},
    "M0": {"長さ": "N = 48・80（印字だけ）"},
}

PRED = {
    "Z0（式から）製造解では `∂_n f` が界面で連続なので、段 1b の右辺の総和の h² の項は、帯の両側で打ち消す：`|Σ 右辺| ÷ Σ|右辺|` は、h² より速く減る": {
        "線": "(1, 2)・位相 1/4・比 10・1e3、N = 48・80・112：`r_k = |Σ 右辺| ÷ Σ|右辺|` の、h に対する傾き（48 → 80、80 → 112）が共に 2.7 以上、または `r_k ≤ 1e-12`（丸め）",
        "見積もり": "`Σ 右辺 = −(h²/24)∮_{帯の縁}∂_n f + O(h⁴)`（離散の Gauss の式）。帯の両側の縁の法線は逆向きで、`∂_n f` は界面で連続（K1）：和は `(h²/24) × ∫_帯 Δf ≈ h² × 帯の幅（∝ h）`＝ h³。"
                    "`cos(2πw)` の因子で、界面に沿っても打ち消す。**74.6 節の D の見込み「傾き 2」は、`f` の跳びを `∂_n f` の跳びと取り違えた物**（98.2 節）",
        "感度": "K3 感度",
        "時刻": "該当しない（定常）",
        "退化": "`Σ|右辺|` が 0 の組は無い",
        "床": "該当しない：式の残りを読む行",
        "型": [TY],
        "固定": dict(FIX, 配置="(1, 2)・位相 1/4"),
        "軸": {"比": [10.0, 1e3]},
        "最小": {TY: "該当しない：見積もりではなく、式（離散の Gauss の式と、∂_n f の連続）"},
    },
}


def setup(n, cfg, a, r):
    g = S1.geo(cfg, a, r)
    m = Mo.Mesh(n, g)
    ex = Mo.Exact(g)
    F, f0 = Mo.exact_fluxes(m, ex)
    return g, m, ex, F, f0, SB.rhs_1b(m, g, ex, f0)


def lap_f(g, ex, x, y, beta, d):
    """相の中の、`f` の 5 点の差分のラプラシアン。"""
    s0 = SB.source(g, ex, x, y, beta)
    return (SB.source(g, ex, x + d, y, beta) + SB.source(g, ex, x - d, y, beta) + SB.source(g, ex, x, y + d, beta) + SB.source(g, ex, x, y - d, beta) - 4.0 * s0) / (d * d)


def gauss_terms(n, cfg, a, r):
    """(Σ 右辺, 主な項 −(h²/24) Σ_{切られていないセル} Δf |セル|, Σ|右辺|)。"""
    g, m, ex, _F, _f0, f = setup(n, cfg, a, r)
    h = 1.0 / n
    lead = 0.0
    for c in m.cells:
        if not c["cut"]:
            lead += -(h * h / 24.0) * float(lap_f(g, ex, c["xc"][0], c["xc"][1], c["beta"], 0.2 * h)) * c["area"]
    return float(f.sum()), lead, float(np.abs(f).sum())


def errs(n, cfg, a, r, form):
    """(行の dict〔A の `_errs`〕, 誤差の場, 距離, 切られたセルの印)。form："M"・"C1"・"C0"。"""
    g, m, ex, F, f0, f = setup(n, cfg, a, r)
    if form == "C0":
        base = Mo.solve(m, f0, ex)
    else:
        base = SB._solve(m, f, ex, form)[0]
    rows = SB._errs(m, g, ex, F, *base)
    xc = m.centroids()
    u = ex.u(xc[:, 0], xc[:, 1])
    dist = g.dist(xc[:, 0], xc[:, 1])
    e = base[0] - u
    e = (e - e[dist > S1.DELTA].mean()) / np.abs(u).max()
    return rows, e, dist, np.array([c["cut"] for c in m.cells])


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


REGS = ("際セル", "近傍", "内部")


def m0_case(cfg, a, r, ns, tag):
    out = {}
    for form in ("M", "C1", "C0"):
        R = [errs(n, cfg, a, r, form) for n in ns]
        out[form] = R
        for reg in REGS:
            v = [x[0][("Q1", reg)][0] for x in R]
            print("%s%s・位相 %s・比 %g・(%s)・[%s]：L∞ %s、傾き %s" % (tag, cfg, a, r, form, reg, "・".join("%.3e" % x for x in v),
                                                                  "・".join("%.2f" % slope(v[i], v[i + 1], ns[i], ns[i + 1]) for i in range(len(ns) - 1))))
    _rows, e, dist, cut = out["M"][-1]
    edges = [0.0, 1 / 64, 1 / 32, 3 / 64, 1 / 16, 5 / 64, 3 / 32, 7 / 64, 1 / 8, 3 / 16, 1 / 4, 1.0]
    prof = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (dist >= lo) & (dist < hi) & ~cut
        if msk.any():
            prof.append("[%.4f, %.4f) %.2e" % (lo, hi, float(np.abs(e[msk]).max())))
    print("%s%s・位相 %s・比 %g・(M)・N = %d：切られていないセルの誤差の最大（界面からの距離ごと）：%s" % (tag, cfg, a, r, ns[-1], "、".join(prof)))
    return out


def tools():
    ok = {}
    g = S1.geo((1, 2), 0.25, 10.0)
    ex = Mo.Exact(g)
    gn = g.gn
    w0 = 0.07                                                              # 界面に沿う位置（cos(2πw) ≠ 0）
    def pt(s, w):                                                          # (s, w) → (x, y)：s = p x + q y、w = −q x + p y
        return (g.p * s - g.q * w) / gn ** 2, (g.q * s + g.p * w) / gn ** 2
    eps = 1e-6
    xi = g.xi0                                                             # 界面：s = ξ0。s > ξ0 が「+」の相（β = r）
    fp = [float(SB.source(g, ex, *pt(xi + k * eps, w0), g.r)) for k in (1, 2)]
    fm = [float(SB.source(g, ex, *pt(xi - k * eps, w0), 1.0)) for k in (1, 2)]
    dp, dm = (fp[1] - fp[0]) / eps, (fm[0] - fm[1]) / eps
    jump = abs(fp[0] - fm[0]) / max(abs(fp[0]), abs(fm[0]))
    dj = abs(dp - dm) / max(abs(dp), abs(dm))
    ok["K1"] = jump >= 0.05 and dj <= 1e-3
    print("(K1) 製造解の右辺・界面の 1 点（比 10）：`f` の跳び（相対）%.3f、片側の `∂_s f` %.4e・%.4e（差 ÷ 大きさ %.1e）  %s" % (jump, dp, dm, dj, "当たり" if ok["K1"] else "外れ"))

    k2, good = [], True
    for cfg in S1.CONFIGS:
        gg = S1.geo(cfg, 0.25, 10.0)
        m = Mo.Mesh(144, gg)
        xc = m.centroids()
        d = gg.dist(xc[:, 0], xc[:, 1])
        want = 0.25 / gg.gn
        good = good and float(d.max()) <= want + 1e-12
        k2.append("%s：距離の最大 %.4f（式 %.4f）、「遠」（> 1/4）の部分セル %d 個、[内部]（> 1/16・切られていない）%d 個 ÷ %d" % (cfg, float(d.max()), want, int((d > SB.FAR).sum()),
                                                                                                   int(((d > S1.DELTA) & ~np.array([c["cut"] for c in m.cells])).sum()), m.nP))
    ok["K2"] = good
    print("(K2) 領域（N = 144・位相 1/4）：%s  %s" % ("。".join(k2), "当たり" if ok["K2"] else "外れ"))

    t1 = SB.t1()
    ok["K3 感度"] = bool(t1["ok"])
    print("(K3 感度) A の道具の行 T1（界面なし）：(M) の傾き %s、(C1) の傾き %s、右辺の和の比 %.1e  %s"
          % ("・".join("%.2f" % x for x in t1["M"]["slopes"]), "・".join("%.2f" % x for x in t1["C1"]["slopes"]), max(t1["M"]["rk"], t1["C1"]["rk"]), "当たり" if ok["K3 感度"] else "外れ"))

    rows, good = [], True
    for n in (48, 80):
        sm, lead, sa = gauss_terms(n, (1, 2), 0.25, 10.0)
        small = abs(sm) <= 1e-12 * sa and abs(lead) <= 1e-12 * sa
        rel = abs(sm - lead) / max(abs(sm), abs(lead), 1e-300)
        good = good and (small or rel <= 0.2)
        rows.append("N = %d：Σ 右辺 %+.3e、主な項 %+.3e（Σ|右辺| %.3e。÷：%.1e・%.1e）" % (n, sm, lead, sa, abs(sm) / sa, abs(lead) / sa))
    ok["K4"] = good
    print("(K4) 離散の Gauss の式（(1, 2)・位相 1/4・比 10）：%s  %s" % ("、".join(rows), "当たり" if ok["K4"] else "外れ"))

    for r in (1.0, 10.0):
        rk = []
        for n in (48, 80):
            sm, _lead, sa = gauss_terms(n, (1, 2), 0.25, r)
            rk.append(abs(sm) / sa)
        print("(M0) (1, 2)・位相 0.25・比 %g：`|Σ 右辺| ÷ Σ|右辺|`（N = 48・80）%.3e・%.3e%s" % (r, rk[0], rk[1], "、傾き %.2f" % slope(rk[0], rk[1], 48, 80) if min(rk) > 0 else ""))
        m0_case((1, 2), 0.25, r, (48, 80), "(M0) ")
    ok["M0"] = True
    return ok


def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for r in (10.0, 1e3):
        rk = []
        for n in (48, 80, 112):
            sm, _lead, sa = gauss_terms(n, (1, 2), 0.25, r)
            rk.append(abs(sm) / sa)
        if max(rk) <= 1e-12:
            rows.append("比 %g：%s（丸め）" % (r, "・".join("%.1e" % x for x in rk)))
            continue
        sl = [slope(rk[i], rk[i + 1], (48, 80, 112)[i], (48, 80, 112)[i + 1]) if rk[i + 1] > 0 else float("inf") for i in (0, 1)]
        hit = hit and all(x >= 2.7 for x in sl)
        rows.append("比 %g：%s、傾き %.2f・%.2f" % (r, "・".join("%.2e" % x for x in rk), sl[0], sl[1]))
    print("Z0：`|Σ 右辺| ÷ Σ|右辺|`（N = 48・80・112）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    return res


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
