"""#482 順 141（B 7488429576、#145 の B 7488399932 の 2。行：G6）：厳密解を入れた時の残りを、**面の流束の単位**で分ける読みの、数学の成立の確かめ。#518 の 107 節。門つき（`_template.entry11`）。
**方式（同一性）**：102 節と同じ問題・同じ連立（A の `prototypes/cutcell2d` を呼ぶだけ：切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素＝線ごとの T）。
  **新しい作り・直しは無い。流すのは確かめ（恒等式）だけ：誤差の成分の大きさ・傾きは、印字しない・読まない**（B の決め：#598 の結果の後、切り分けが要ると決めてから）。
分け方（107.1 節。紙の上の 5 つの確かめの結論）
  (M) の式は、面ごとに 1 つの数 `F_h` を持つ流束の形に書ける：`K_T φ = D Φ(φ)`、`Φ = M_r⁻¹D_rᵀφ`（塊の外）・`T diag(b) Tᵀ D_kᵀφ`（塊 k）、`F_h = −Φ`。
  面ごとの「厳密な流束」`F^ref`（決め事 1：**その面の流束の式が近似している量**）
    帯の面（切られたセルの辺。切られていないセルと共有する縁の面を含む）：面の上の積分 `F* = ∫β∇u·ν`（A の `exact_fluxes`）。
    切られていないセルどうしの面（塊・短い塊）：点の値の型 `G = h β [∂_n u − (h²/24)∂_n³u + (7h⁴/5760)∂_n⁵u − (31h⁶/967680)∂_n⁷u]`（面の中点。`δ(G) = h² ×（発散の、その向きの分の点の値）` になる量：線ごとの T の式が近似している物）。
  `ρ = K_T φ* + f = D δF + r_mix`、`δF = F^ref − F_h(φ*)`、`r_mix = f − D F^ref`。
    `r_mix` は、切られたセルで厳密に 0、塊の縁でない切られていないセルで級数の打ち切りまで 0。**塊の縁のセル（切られたセルと面を共有する、切られていないセル）にだけ残る**：
    縁の面で、帯の側が要る量（面の積分）と、塊の側が要る量（点の値の型）の差（決め事 2：この差は、流束ではなく、源項として、切られていない側のセルに置く）。
  `δF` を、面の置き場所で分ける：帯／短い塊（T = I）／塊の端（端から 6 面以内）／塊の中。**面で切るので、どの成分の右辺 `D(χ δF)` も、各面が両側のセルに逆の符号で入る形のまま：総和は 0。**
  誤差：`e = e_帯 + e_短 + e_端 + e_中 + e_混`、`K_T e_X = −（成分の右辺）`（同じ解き・同じ定数の取り方）。
道具の行（`--tools`。**どの行も、恒等式の残差だけを印字する**）
  (K1) 面の流束の形：`D Φ(φ*)` ＝ 102 節の台本の `kt_apply(φ*)`（差 ≤ 1e-12 × 最大）。`D` の列の和（面ごと）＝ 0（各面が、両側に逆の符号で入る）。
  (K2) 残りの分解の恒等式：`ρ − [Σ_X D(χ_X δF) + r_mix]` ≤ 1e-12 × 最大（N = 48・80）。
  (K3) 可解の条件：流束の 4 つの成分の右辺の総和 ÷ Σ|右辺| ≤ 1e-12。`Σ r_mix` ＝ 右辺の総和（102 節の値：N = 48 で +8.892e-05 × Σ|右辺|）と相対 1e-6 で一致。
  (K4) 源項の置き場所：`r_mix` は、切られたセルで ≤ 1e-10（÷ 面積 ÷ 右辺の最大。A の積分の丸め）、塊の縁でない切られていないセルで ≤ 1e-6。
  (K5) ゲージ：成分の誤差の和 − 全体の誤差（102 節の `err("M")`）の最大 ≤ 1e-7（N = 48）。
  (S1 感度) 物差しが、決め事 1 の誤りを見る：塊の面の「厳密な流束」に、点の値の型ではなく面の積分 `F*` を入れると、塊の縁でない切られていないセルの `r_mix` が 1e-6 より大きい（＝ K4 が外れる）。
見込み：下の PRED（恒等式 Z0 だけ：N = 80 で K2・K3・K5 と同じ式）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry11  # noqa: E402

_spec = importlib.util.spec_from_file_location("p137", os.path.join(_here, "482_137_cond10_new_check.py"))
P137 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P137)
SB, TL = P137.SB, P137.TL
PARTS = ("帯", "短", "端", "中")
EDGE = 6
TY = P137.TY
FIX = dict(P137.FIX, 腕="(M)", 塊の端="端から 6 面以内", 厳密な流束="帯：面の積分。塊・短い塊：点の値の型（級数 4 項）")
SER = (1.0, -1.0 / 24, 7.0 / 5760, -31.0 / 967680)


def dn_u(ex, x, y, beta, n, axis):
    """`∂_x^n u`（axis = 0）か `∂_y^n u`（axis = 1）。`u = V(ψ)G(w)`、`ψ = px + qy`、`w = −qx + py`。同じ相の中の点で。"""
    g = ex.g
    s, w = g.psi(x, y), -g.q * x + g.p * y
    a, b = (g.p, -g.q) if axis == 0 else (g.q, g.p)
    out = 0.0
    for k in range(n + 1):
        if k == 0:
            Vk = ex.V(s)
        else:
            Vk = ((2 * np.pi) ** (k - 1) * np.sin(2 * np.pi * s + (k - 1) * np.pi / 2) + (ex.c0 if k == 1 else 0.0)) / beta
        j = n - k
        Gj = (ex.cm if j == 0 else 0.0) + (2 * np.pi) ** j * np.cos(2 * np.pi * w + ex.th + j * np.pi / 2)
        out = out + math.comb(n, k) * a ** k * b ** j * Vk * Gj
    return out


class Split:
    def __init__(self, n, ref_blocks="point"):
        cc = P137.case(n)
        self.cc, m = cc, cc.m
        h = m.h
        D, M = m.operators()
        self.D, M = sp.csr_matrix(D), sp.csr_matrix(M)
        blks, short = TL.blocks(m)
        inb = np.zeros(m.nF, bool)
        cat = np.full(m.nF, "帯", dtype=object)
        cutdof = np.zeros(m.nF, bool)
        for c in m.cells:
            if c["cut"]:
                for d in c["edges"]:
                    cutdof[d[0]] = True
        cat[~cutdof] = "短"
        for (_o, _l, dofs, per) in blks:
            inb[dofs] = True
            for i, d in enumerate(dofs):
                cat[d] = "中" if (per or (EDGE <= i < len(dofs) - EDGE)) else "端"
        self.cat, self.cutdof = cat, cutdof
        # 流束の形：Φ(φ*)
        rest = np.flatnonzero(~inb)
        g = self.D.T @ cc.u
        Phi = np.zeros(m.nF)
        Phi[rest] = spl.spsolve(M[rest][:, rest].tocsc(), g[rest])
        diag = M.diagonal()
        for (_o, _l, dofs, per) in blks:
            T = TL.checked_system(len(dofs), h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            Phi[dofs] = T @ (bb * (T.T @ g[dofs]))
        self.Phi = Phi
        # 厳密な流束
        Fref = cc.F.copy()
        idx = np.flatnonzero(~cutdof)
        seg = [m.dof_seg[d] for d in idx]
        ax = np.array([s_[0][0] for s_ in seg])
        ay = np.array([s_[0][1] for s_ in seg])
        bx = np.array([s_[1][0] for s_ in seg])
        by = np.array([s_[1][1] for s_ in seg])
        vert = np.abs(ax - bx) < 1e-12                         # 縦の線分＝ x の向きの面
        xm, ym = 0.5 * (ax + bx), 0.5 * (ay + by)
        beta = P137.beta_of(cc.g, cc.g.psi(xm, ym))
        if ref_blocks == "point":
            G = np.zeros(len(idx))
            for t, co in enumerate(SER):
                nn = 2 * t + 1
                G += co * h ** (2 * t) * np.where(vert, dn_u(cc.ex, xm, ym, beta, nn, 0), dn_u(cc.ex, xm, ym, beta, nn, 1))
            # 向きは、A の自由度の向き（`dof_seg` の 3 つ目：切られていないセルどうしの面は +x か +y）
            ov = np.array([s_[2] for s_ in seg])
            sgn = np.where(vert, ov[:, 0], ov[:, 1])
            assert np.all(np.abs(np.abs(sgn) - 1.0) < 1e-12), "切られていないセルどうしの面の向きが、軸の向きでない"
            Fref[idx] = sgn * h * beta * G
            self.sign_ok = float(np.abs(Fref[idx] - cc.F[idx]).max() / np.abs(cc.F).max())
        self.Fref = Fref
        self.dF = Fref + Phi                                       # δF = F^ref − F_h(φ*)、F_h = −Φ
        self.rho = self.D @ Phi + cc.f
        self.rmix = cc.f - self.D @ Fref
        self.comp = {k: self.D @ np.where(cat == k, self.dF, 0.0) for k in PARTS}
        self.area = np.array([c["area"] for c in m.cells])
        self.smax = float(np.abs(cc.f / self.area).max())

    def errors(self):
        cc = self.cc
        out = {k: P137_norm(cc, SB._solve(cc.m, v, None, "M")[0][0]) for k, v in self.comp.items()}
        out["混"] = P137_norm(cc, SB._solve(cc.m, self.rmix, None, "M")[0][0])
        return out


def P137_norm(cc, phi):
    return (phi - phi[cc.dist > P137.NEAR].mean()) / np.abs(cc.u).max()


_SP = {}


def split(n, ref_blocks="point"):
    key = (n, ref_blocks)
    if key not in _SP:
        _SP[key] = Split(n, ref_blocks)
    return _SP[key]


def identities(n):
    """返す：dict（恒等式の残差だけ）。"""
    S = split(n)
    cc = S.cc
    sc = float(np.abs(S.rho).max())
    r2 = float(np.abs(S.rho - (sum(S.comp.values()) + S.rmix)).max() / sc)
    sabs = float(np.abs(cc.f).sum())
    r3 = max(abs(float(v.sum())) for v in S.comp.values()) / sabs
    r3b = abs(float(S.rmix.sum()) - float(cc.f.sum())) / abs(float(cc.f.sum()))
    em = cc.edge_mask()
    rel = np.abs(S.rmix) / S.area / S.smax
    r4a = float(rel[cc.cut].max())
    r4b = float(rel[(~cc.cut) & (~em)].max())
    return {"分解": r2, "流束の成分の総和": r3, "源項の総和と右辺の総和": r3b, "源項：切られたセル": r4a, "源項：塊の縁でないセル": r4b, "右辺の総和": float(cc.f.sum()) / sabs}


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 48）"},
    "K2": {"長さ": "該当しない：静的（N = 48・80）"},
    "K3": {"長さ": "該当しない：静的（N = 48・80）"},
    "K4": {"長さ": "該当しない：静的（N = 48・80）"},
    "K5": {"長さ": "該当しない：静的（N = 48）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 48）"},
}

PRED = {
    "Z0（恒等式）面の流束で分けた成分は、(a) 和が残りに等しい、(b) 流束の成分の右辺の総和が 0、(c) 成分ごとの誤差の和が全体の誤差に等しい": {
        "線": "102.1 節の問題・(M)・N = 112：(a) 分解の残差 ≤ 1e-12 × 最大、(b) 流束の 4 成分の右辺の総和 ÷ Σ|右辺| ≤ 1e-12、(c) 成分の誤差の和 − 全体の誤差の最大（÷ 解の最大）≤ 1e-7",
        "見積もり": "(a) `ρ = DΦ + f = D(F^ref + Φ) + (f − D F^ref)`（代数）。(b) 面で切った流束の発散は、各面が両側のセルに逆の符号で入る：列の和 0。(c) `K_T e = −ρ` の線形",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112]},
        "最小": {TY: "該当しない：恒等式（道具の行 K2・K3・K5 で N = 48・80 を見る）"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
    },
}


def tools():
    ok = {}
    S = split(48)
    cc = S.cc
    kp = cc.kt_apply(cc.u)
    e1 = float(np.abs(S.D @ S.Phi - kp).max() / np.abs(kp).max())
    e1b = float(np.abs(np.asarray(S.D.sum(axis=0)).ravel()).max())
    ok["K1"] = e1 <= 1e-12 and e1b <= 1e-12
    print("(K1) `D Φ(φ*)` − `kt_apply(φ*)`（相対）%.1e、`D` の列の和の最大 %.1e、点の値の型の流束 − 面の積分（÷ 最大。目安：h² の程度）%.1e  %s" % (e1, e1b, S.sign_ok, "当たり" if ok["K1"] else "外れ"))
    ids = {n: identities(n) for n in (48, 80)}
    ok["K2"] = all(ids[n]["分解"] <= 1e-12 for n in ids)
    print("(K2) 残りの分解の恒等式の残差（N = 48・80。÷ 最大）%s  %s" % ("・".join("%.1e" % ids[n]["分解"] for n in ids), "当たり" if ok["K2"] else "外れ"))
    ok["K3"] = all(ids[n]["流束の成分の総和"] <= 1e-12 and ids[n]["源項の総和と右辺の総和"] <= 1e-6 for n in ids) and abs(ids[48]["右辺の総和"] / 8.892e-05 - 1.0) <= 1e-3
    print("(K3) 流束の 4 成分の右辺の総和 ÷ Σ|右辺| の最大（N = 48・80）%s。`Σ r_mix` − 右辺の総和（相対）%s。右辺の総和 ÷ Σ|右辺|（N = 48）%+.3e  %s" % (
        "・".join("%.1e" % ids[n]["流束の成分の総和"] for n in ids), "・".join("%.1e" % ids[n]["源項の総和と右辺の総和"] for n in ids), ids[48]["右辺の総和"], "当たり" if ok["K3"] else "外れ"))
    ok["K4"] = all(ids[n]["源項：切られたセル"] <= 1e-10 and ids[n]["源項：塊の縁でないセル"] <= 1e-6 for n in ids)
    print("(K4) `r_mix`（÷ 面積 ÷ 右辺の最大）：切られたセル %s、塊の縁でない切られていないセル %s（N = 48・80）  %s" % (
        "・".join("%.1e" % ids[n]["源項：切られたセル"] for n in ids), "・".join("%.1e" % ids[n]["源項：塊の縁でないセル"] for n in ids), "当たり" if ok["K4"] else "外れ"))
    pe = S.errors()
    e5 = float(np.abs(sum(pe.values()) - cc.err("M")).max())
    ok["K5"] = e5 <= 1e-7
    print("(K5) 成分（帯・短・端・中・混）の誤差の和 − 全体の誤差の最大（N = 48。÷ 解の最大）%.1e  %s" % (e5, "当たり" if ok["K5"] else "外れ"))
    Sb = Split(48, ref_blocks="integral")
    rel = np.abs(Sb.rmix) / Sb.area / Sb.smax
    v = float(rel[(~cc.cut) & (~cc.edge_mask())].max())
    ok["S1 感度"] = v > 1e-6
    print("(S1 感度) 塊の面の厳密な流束に、面の積分を入れた時（決め事 1 の誤り）：塊の縁でない切られていないセルの `r_mix` %.1e（> 1e-6 で、物差しが見る）  %s" % (v, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    S = split(112)
    ids = identities(112)
    e5 = float(np.abs(sum(S.errors().values()) - S.cc.err("M")).max())
    hit = ids["分解"] <= 1e-12 and ids["流束の成分の総和"] <= 1e-12 and e5 <= 1e-7
    print("    N = 112：(a) 分解の残差 %.1e、(b) 流束の成分の右辺の総和 ÷ Σ|右辺| %.1e、(c) 成分の誤差の和 − 全体の誤差 %.1e。源項：切られたセル %.1e・塊の縁でないセル %.1e" % (
        ids["分解"], ids["流束の成分の総和"], e5, ids["源項：切られたセル"], ids["源項：塊の縁でないセル"]))
    print("Z0：面の流束で分けた成分の恒等式  %s" % ("当たり" if hit else "外れ"))
    return {keys[0]: hit}


if __name__ == "__main__":
    entry11(tools, main, {}, PRED, TOOLS, __file__)
