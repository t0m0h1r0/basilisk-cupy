"""#482 順 123 の (c)（B 7459177639・#145 の B 7459177240 の 5 の (c)。行：G7・G2）：帯の並進（Y7 の型）での、(A1m) の「運ぶ項 + 拘束」。#518 の 86.4 節。門つき（`_template.entry10`）。
**試作の `Grid3`・`Transport3Box`（提供側の輸送）を呼ぶだけ**（`482_74_p1c_specific_term.py` の `Mode` の部品を通す：コードの対応は 36.0 節の表）。**新しい方式は作っていない**：
85 節の (A1m)（#507 の形 ＝ `g = √m u` の中点則）を、試作の格子の面の質量と、試作の掃過の質量の流束で組んだ、線形の作用素の計算。非粘性（Y7 は粘性 0）なので、(A3) は (A1m) と同じ物。
配置：Y7 の型（36 節）：N × N・周期、帯 [N/8, 3N/8)、一様な基の流れ U = (1, 0)、`Δt = 0.25 h`（4 ステップで帯が 1 セル進む：k = 0〜3。k = 0 が、縁が面の上）、y の波数 m の成分（未知数 4N）。
作り
  質量 `m_k`：試作の `face_mass`（配置 f_k。f_{k+1} は、試作の輸送で進めた物）。
  **質量の流束（1 ステップの時間の積分）`F`**：試作の提供側の輸送の行列 `T_d`（運動量の上で `m₂T_d = m₀ − 出る流束 + 入る流束`）から読む：`F_i = m₀_i − m₂_i (T_d)_ii`（制御体積 i の下流の面）。
    道具の行で、`m₂_i (T_d)_{i,i−1} = F_{i−1}`（上流の隣）と、`m₂ = m₀ − F_i + F_{i−1}`（質量の保存）を確かめる。u の制御体積と v の制御体積で、別の F。
  運ぶ項 `L(F) u = −Δ(F ĉ(u)) + ½ u ΔF`（83.1 節）。運ぶ値 2 通り：θ = 1（提供側）、θ = 0（両側の平均）。
  **(A1m)**：`s = √m`、`S = ½(s_k + s_{k+1})`、`[2S² − L(F)] U + (拘束の乗数) = 2 S g_n`、`D U = 0`（D：試作の離散の発散の、波数 m の成分）、`ĝ = 2SU − g_n`、終わりに `D s_{k+1}⁻¹ g = 0` へ直交に射影。
    拘束は、`D` の零空間の基底 Z の上で解く（`U = Z y`）。
  (A2) の型（対照）：同じ式で、`S` を「ステップの中央の配置（試作の輸送で Δt/2 進めた物）の質量の平方根」にした物（段の質量を、その時刻の値から取る形）。
  基準（対照）：`482_74` の `build()` の P1c の 1 ステップ `L_k = P₂T(I − G_k)`（K-A の輸送）と、素の形 `P₂T`。
読む量：1 ステップの写像の、質量のノルム `M_k → M_{k+1}` での作用素のノルム（全体の上）。運ぶ項だけ（拘束なし）の写像が、一様な場を保つ残り `max|T 1 − 1|`（u・v の制御体積の線の上：波数に依らない）。
道具の行（`--tools`）
  (K1) 流束の読み：`m₂ (T_d)_{i,i−1} − F_{i−1}` と `m₂ − (m₀ − F_i + F_{i−1})` の最大 ÷ 質量の最大 ≤ 1e-10、`T_d` のほかの成分 ≤ 1e-10（N = 32、密度比 1e3・1e6、k = 0〜3、u・v）。F ≥ −1e-12。
  (K2) 基準の既知の答え：P1c × K-A の k = 0 の 1 ステップのノルムが、36.3 節の表の値（N = 64・m = 4：密度比 1e3 で 1.0755、1e6 で 588.4）の 0.99〜1.01 倍。素の形は 1 + 1e-6 以下。
  (K3) 密度比 1 の既知の答え：(A1m)（θ = 0）の写像が、一様な質量の、反対称の運ぶ項の Cayley 変換（発散 0 の上）と同じ（N = 32、差 ≤ 1e-10）。
  (S1 感度) 物差しが増えを見る：基準の P1c × K-A・密度比 1e6・k = 0 のノルム ≥ 100（既知の違反：36.3 節）。
  (S2 感度) 一様な場の物差しが違反を見る：(A2) の型の運ぶ項で、`max|T 1 − 1|` ≥ 1e-3（N = 32、密度比 1e3）。
  (M0) 最小の組（印字）：N = 32、m = 4、密度比 1e3・1e6。
見込み：下の PRED。**段 1（08ef0c3）は、定理の見込み L1 だけ。段 2（このコミット）で、M0 の印字を見た後に、L2 を足して固定した。**

実行の記録
  2026-12-06 段 1（08ef0c3）`--tools`（19 秒）：6 行とも当たり。K1 6.7e-16・流束の最小 0。K2 1.0755・588.4・素の形 1.000000。K3 1.2e-15。S1 588.4。S2 4.335。
    M0（N = 32・m = 4）：(A1m) のノルム − 1 は 3.0e-10 以下（密度比 1e6・θ = 0 の丸め）、一様な場の残り 2.4e-10 以下。(A2) の型：ノルム − 1 は 2.8e-10 以下、一様な場の残り（k = 0〜3）
      密度比 1e3：6.16e-02・3.23e-03・1.01e-02・4.34（θ = 1）、2.16e-01・4.24e-03・6.47e-03・3.76（θ = 0）。1e6：…・166、…・147。基準の P1c × K-A：1.164（1e3）・887.3（1e6）、素の形 1.000000。
  段 2（4f5a470）`--read`：退化の確かめの assert で止まった（結果は出ていない）。1106e8d（退化の決まりのとおり、読まずに印字する作りに）で流した：見込み 2 本、外れ 0 本。`--ack … 0`。
    L1：160 組で、ノルム − 1 の最大 +4.02e-10、一様な場の残りの最大 2.39e-10。**N = 32・m = 16 の 16 組は退化（流束の最小 −4.9e-04、読みの残り 1.0）：読んでいない**
      （y の波数が格子の限界 N/2 で、正弦の成分が 0 になり、`Mode` の成分の取り方が使えない）。
    L2：一様な場の残り 13.85・15.69（密度比 1e4：θ = 0・1）、45.90・51.71（1e5）。ノルム − 1 は 7.7e-11 以下。
  測るだけの行 `--measure spec`（1106e8d、36 秒）：数は #518 の 86.4 節の表。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p74", os.path.join(_here, "482_74_p1c_specific_term.py"))
P74 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P74)
TY = "Y7 の型の帯の並進（試作の格子・提供側の掃過の流束）"
FIX = {"配置": "Y7 の型（帯 [N/8, 3N/8)・U = (1, 0)・周期）1 つ", "刻み": "Δt = 0.25 h（4 ステップで 1 セル）", "粘性": "0", "流束": "試作の提供側の輸送から読んだ、1 ステップの時間の積分",
       "界面": "格子にそろう平らな帯（斜め・曲がった界面は入っていない）", "擾乱": "y の波数 m の成分（線形）"}

TOOLS = {
    "K1": {"長さ": "N = 32、k = 0〜3"},
    "K2": {"長さ": "N = 64、m = 4、k = 0〜3"},
    "K3": {"長さ": "N = 32、m = 4、k = 0"},
    "S1 感度": {"長さ": "N = 64、m = 4、k = 0"},
    "S2 感度": {"長さ": "N = 32、k = 0〜3"},
    "M0": {"長さ": "N = 32、m = 4、k = 0〜3（印字だけ）"},
}

PRED = {
    "L1（定理）(A1m) の「運ぶ項 + 拘束」は、帯の並進の配置で、密度比に依らず、質量のノルムを増やさない。運ぶ項は、一様な場を丸めで保つ": {
        "線": "N = 32・64、m = 1・4・16、密度比 1e3・1e4・1e5・1e6、θ = 0・1、k = 0〜3：1 ステップのノルム ≤ 1 + 1e-8。運ぶ項だけの `max|T 1 − 1|` ≤ 1e-8（u・v の線、同じ密度比・N・k）",
        "見積もり": "補題 119-1（M = 0 の中点則・段の拘束・(H)：提供側と両側の平均）、補題 119-2・122-2（`S = ½(s_k + s_{k+1})` と `m₂ − m₀ = −ΔF` で、一様な場が解）",
        "感度": "S1 感度",
        "時刻": "k = 0〜3 の各ステップ（1 周期）",
        "退化": "読んだ流束 F が負（−1e-12 より小さい）の組は読まない（道具の行 K1 で見る）",
        "床": "該当しない：1・0 との差を読む行。許しの幅 1e-8 は、密度比 1e6 の丸め（M0 で見る）より大きく、基準の違反（1e3 で 0.0755）の 1e-6 以下",
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [32, 64], "波数": [1, 4, 16], "密度比": [1e3, 1e4, 1e5, 1e6], "θ": [0.0, 1.0]},
        "最小": {TY: "該当しない：見積もりではなく、定理（補題 119-1・119-2・122-2）"},
    },
    "L2 対照：(A2) の型（段の質量を、ステップの中央の配置の値から取る）は、帯の並進で、一様な場を保たない。ノルムは増えない": {
        "線": "N = 64、密度比 1e4・1e5、θ = 0・1：運ぶ項の `max|T 1 − 1|` の、k = 0〜3 の最大が 1.0 以上。1 ステップのノルム（m = 4）は 1 + 1e-8 以下",
        "見積もり": "M0（N = 32）：一様な場の残りの最大は、密度比 1e3 で 4.34（θ = 1）・3.76（θ = 0）、1e6 で 166・147（密度比の 0.53 乗の程度）→ 1e4 で 13 前後、1e5 で 45 前後。"
                  "ノルムは、段の質量が何でも増えない（補題 119-1）",
        "感度": "S2 感度",
        "時刻": "k = 0〜3 の各ステップ",
        "退化": "L1 と同じ",
        "床": 1e10,   # 読む量（1 以上）÷ 丸め（M0：(A1m) の同じ量で 2.4e-10 以下）
        "型": [TY],
        "固定": dict(FIX, 格子="N = 64", 波数="m = 4（ノルムの行）", 段の質量="試作の輸送で Δt/2 進めた配置の、面の質量"),
        "軸": {"密度比": [1e4, 1e5], "θ": [0.0, 1.0]},
        "最小": {TY: {"組": "M0：N = 32・m = 4、密度比 1e3・1e6、θ = 0・1（一様な場の残りの最大の、最も小さい値：密度比 1e3・θ = 0）", "値": 3.76, "式": 1.0,
                      "軸の値": {"密度比": [1e3, 1e6], "θ": [0.0, 1.0]}}},
    },
}


def ring_L(F, theta):
    """輪の上の `L u = −Δ(F ĉ(u)) + ½ u ΔF`（F ≥ 0：下流は番号の大きい向き。F_i：制御体積 i と i + 1 の間の面）。"""
    n = F.size
    I = np.eye(n)
    R = np.roll(I, -1, axis=0)
    FC = F[:, None] * (0.5 * (I + R) - 0.5 * theta * (R - I))
    return -(FC - np.roll(FC, 1, axis=0)) + 0.5 * np.diag(F - np.roll(F, 1))


class Band:
    """Y7 の型の配置の、波数 m の成分の上の作用素（試作を呼んで作る）。"""

    def __init__(self, n, ratio, m):
        self.n, self.ratio, self.m = n, ratio, m
        self.md = P74.Mode(n, ratio, m, carry="donor")                  # 提供側の輸送（流束を読む為）
        self.nc = self.md.ncyc
        D, _G = self.md.DG()
        self.D = D
        self.Z = null_space(D)
        self.Sb = self.md.shift_back()
        self._td = {}

    def mass(self, k):
        return self.md.mass(k) if k < self.nc else self.Sb.T @ self.md.mass(0)

    def flux(self, k):
        """(F〔4n：uc・us・vc・vs の並び。uc と us、vc と vs は同じ〕, 読みの残りの最大 ÷ 質量の最大)。"""
        n = self.n
        if k not in self._td:
            self._td[k] = self.md.Tm(k)
        T, m0, m2 = self._td[k], self.mass(k), self.mass(k + 1)
        F = m0 - m2 * np.diag(T)
        res = 0.0
        MT = m2[:, None] * T
        expect = np.diag(m0 - F)
        for b in range(4):
            sl = slice(b * n, (b + 1) * n)
            Fb = F[sl]
            E = expect[sl, sl] + np.roll(np.diag(Fb), 1, axis=0)          # (i, i − 1) に F_{i−1}
            res = max(res, float(np.abs(MT[sl, sl] - E).max()))
            res = max(res, float(np.abs(m2[sl] - (m0[sl] - Fb + np.roll(Fb, 1))).max()))
        off = MT.copy()
        for b in range(4):
            off[b * n:(b + 1) * n, b * n:(b + 1) * n] = 0.0
        res = max(res, float(np.abs(off).max()))
        return F, res / float(m0.max())

    def Lfull(self, k, theta):
        n = self.n
        F, _ = self.flux(k)
        L = np.zeros((4 * n, 4 * n))
        for b in range(4):
            L[b * n:(b + 1) * n, b * n:(b + 1) * n] = ring_L(F[b * n:(b + 1) * n], theta)
        return L

    def smid(self, k):
        """ステップの中央の配置の質量の平方根（(A2) の型）：試作の輸送で Δt/2 進めた f から。"""
        n = self.n
        one, zero = np.ones((n, n)), np.zeros((n, n))
        fh, _, _ = self.md.T.step(self.md.f[k], one.copy(), zero.copy(), one.copy(), zero.copy(), 0.5 * self.md.dt)
        mu, mv = self.md.g.face_mass(np.asarray(fh, float))
        return np.sqrt(np.concatenate([mu[:, 0], mu[:, 0], mv[:, 0], mv[:, 0]]))

    def a1m(self, k, theta, kind="A1m", constrained=True):
        """g の上の 1 ステップの写像 Φ（kind = "A2"：S をステップの中央の質量から）。constrained = False：運ぶ項だけ。返す：(Φ, s₀, s₂)。"""
        s0, s2 = np.sqrt(self.mass(k)), np.sqrt(self.mass(k + 1))
        S = 0.5 * (s0 + s2) if kind == "A1m" else self.smid(k)
        L = self.Lfull(k, theta)
        nz = 4 * self.n
        if not constrained:
            U = np.linalg.solve(2.0 * np.diag(S * S) - L, 2.0 * np.diag(S))
            return 2.0 * S[:, None] * U - np.eye(nz), s0, s2
        Z = self.Z
        My = 2.0 * (Z.T * (S * S)[None, :]) @ Z - Z.T @ L @ Z
        Y = np.linalg.solve(My, 2.0 * Z.T * S[None, :])                  # y = Y g
        ghat = 2.0 * (S[:, None] * Z) @ Y - np.eye(nz)
        Pz = (s2[:, None] * Z) @ np.linalg.solve((Z.T * (s2 * s2)[None, :]) @ Z, Z.T * s2[None, :])   # g の上の、D s₂⁻¹ g = 0 への直交の射影
        return Pz @ ghat, s0, s2

    def norm_a1m(self, k, theta, kind="A1m"):
        Phi, s0, s2 = self.a1m(k, theta, kind)
        return float(np.linalg.norm(Phi, 2))

    def free(self, k, theta, kind="A1m"):
        Phi, s0, s2 = self.a1m(k, theta, kind, constrained=False)
        return float(np.abs((Phi @ s0) / s2 - 1.0).max())


_BASE = {}


def base(n, ratio, m):
    if (n, ratio, m) not in _BASE:
        md = P74.Mode(n, ratio, m, carry="KA").build()
        _BASE[(n, ratio, m)] = ([md.wnorm(md.Lc[k], k, k + 1) for k in range(md.ncyc)], [md.wnorm(md.Lp[k], k, k + 1) for k in range(md.ncyc)])
    return _BASE[(n, ratio, m)]


def tools():
    ok = {}
    worst, fmin = 0.0, 0.0
    for ratio in (1e3, 1e6):
        B = Band(32, ratio, 4)
        for k in range(4):
            F, res = B.flux(k)
            worst, fmin = max(worst, res), min(fmin, float(F.min()))
    ok["K1"] = worst <= 1e-10 and fmin >= -1e-12
    print("(K1) 流束の読みの残りの最大 ÷ 質量の最大 %.1e、流束の最小 %.1e  %s" % (worst, fmin, "当たり" if ok["K1"] else "外れ"))
    c3, p3 = base(64, 1e3, 4)
    c6, p6 = base(64, 1e6, 4)
    ok["K2"] = 0.99 <= c3[0] / 1.0755 <= 1.01 and 0.99 <= c6[0] / 588.4 <= 1.01 and max(p3 + p6) <= 1 + 1e-6
    print("(K2) 基準の P1c × K-A の k = 0 のノルム（N = 64・m = 4）：密度比 1e3 %.4f（表 1.0755）、1e6 %.1f（表 588.4）。素の形の最大 %.6f  %s" % (c3[0], c6[0], max(p3 + p6), "当たり" if ok["K2"] else "外れ"))
    B1 = Band(32, 1.0, 4)
    Phi, s0, s2 = B1.a1m(0, 0.0)
    L = B1.Lfull(0, 0.0)
    Z = B1.Z
    Pz = Z @ Z.T
    A = Z.T @ L @ Z
    c = float(B1.mass(0)[0])                                            # 密度比 1：面の質量は全て同じ値 c（= ρ × 体積）
    assert float(np.abs(B1.mass(0) - c).max()) <= 1e-12 * c
    Cay = Z @ np.linalg.solve(2.0 * c * np.eye(A.shape[0]) - A, 2.0 * c * np.eye(A.shape[0]) + A) @ Z.T   # 一様な質量 c：発散 0 の上の Cayley 変換（L は、時間で積分した流束の形）
    d3 = float(np.abs(Phi @ Pz - Cay).max())
    ok["K3"] = d3 <= 1e-10
    print("(K3) 密度比 1：(A1m)（θ = 0）− 発散 0 の上の Cayley 変換（N = 32）%.1e  %s" % (d3, "当たり" if ok["K3"] else "外れ"))
    ok["S1 感度"] = c6[0] >= 100.0
    print("(S1 感度) 基準の P1c × K-A・密度比 1e6・k = 0 のノルム %.1f  %s" % (c6[0], "当たり" if ok["S1 感度"] else "外れ"))
    B3 = Band(32, 1e3, 4)
    f2 = max(B3.free(k, 1.0, "A2") for k in range(4))
    ok["S2 感度"] = f2 >= 1e-3
    print("(S2 感度) (A2) の型の運ぶ項：一様な場の残りの最大（N = 32、密度比 1e3）%.3e  %s" % (f2, "当たり" if ok["S2 感度"] else "外れ"))
    for ratio in (1e3, 1e6):
        B = Band(32, ratio, 4)
        cb, pb = base(32, ratio, 4)
        for th in (1.0, 0.0):
            print("(M0) N = 32・m = 4・密度比 %.0e・θ = %.0f：(A1m) のノルム − 1（k = 0〜3）%s｜一様な場の残り %s｜(A2) の型：ノルム − 1 %s、一様な場の残り %s"
                  % (ratio, th, "・".join("%+.1e" % (B.norm_a1m(k, th) - 1) for k in range(4)), "・".join("%.1e" % B.free(k, th) for k in range(4)),
                     "・".join("%+.1e" % (B.norm_a1m(k, th, "A2") - 1) for k in range(4)), "・".join("%.2e" % B.free(k, th, "A2") for k in range(4))))
        print("(M0) N = 32・m = 4・密度比 %.0e：基準の P1c × K-A のノルム（k = 0〜3）%s、素の形 %s" % (ratio, "・".join("%.4g" % x for x in cb), "・".join("%.6f" % x for x in pb)))
    ok["M0"] = True
    return ok


def main():
    worst, wfree, n = -9.0, 0.0, 0
    for N in (32, 64):
        for m in (1, 4, 16):
            for ratio in (1e3, 1e4, 1e5, 1e6):
                B = Band(N, ratio, m)
                for k in range(4):
                    Fk, resk = B.flux(k)
                    if Fk.min() < -1e-12 or resk > 1e-10:                    # 退化の決まり：読まない（値を印字する）
                        print("    L1：N = %d・m = %d・密度比 %.0e・k = %d は退化（流束の最小 %.3e、読みの残り %.1e。質量の最大 %.3e）：読まない" % (N, m, ratio, k, float(Fk.min()), resk, float(B.mass(k).max())))
                        continue
                    for th in (0.0, 1.0):
                        worst = max(worst, B.norm_a1m(k, th) - 1.0)
                        wfree = max(wfree, B.free(k, th))
                        n += 1
    hit = worst <= 1e-8 and wfree <= 1e-8
    print("L1：(A1m) の 1 ステップのノルム − 1 の最大 %+.2e、運ぶ項の一様な場の残りの最大 %.2e（%d 組）  %s" % (worst, wfree, n, "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}
    hit, rows = True, []
    for ratio in (1e4, 1e5):
        B = Band(64, ratio, 4)
        for th in (0.0, 1.0):
            fr = max(B.free(k, th, "A2") for k in range(4))
            nr = max(B.norm_a1m(k, th, "A2") for k in range(4)) - 1.0
            hit = hit and fr >= 1.0 and nr <= 1e-8
            rows.append("密度比 %.0e・θ = %.0f：一様な場の残り %.3e、ノルム − 1 %+.1e" % (ratio, th, fr, nr))
    print("L2：(A2) の型（N = 64）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    return res


def measure_spec():
    """測るだけ：86.4 節の表に写す数（N = 64、m = 4、k = 0〜3）。"""
    for ratio in (1e3, 1e4, 1e5, 1e6):
        B = Band(64, ratio, 4)
        cb, pb = base(64, ratio, 4)
        row = []
        for th in (1.0, 0.0):
            row.append("θ = %.0f：(A1m) のノルム − 1 の最大 %+.1e・一様な場の残りの最大 %.1e／(A2) の型：ノルム − 1 %+.1e・一様な場の残り %s"
                       % (th, max(B.norm_a1m(k, th) for k in range(4)) - 1, max(B.free(k, th) for k in range(4)), max(B.norm_a1m(k, th, "A2") for k in range(4)) - 1,
                          "・".join("%.2e" % B.free(k, th, "A2") for k in range(4))))
        print("密度比 %.0e：%s｜基準の P1c × K-A のノルム（k = 0〜3）%s、素の形の最大 %.6f" % (ratio, "｜".join(row), "・".join("%.4g" % x for x in cb), max(pb)))


if __name__ == "__main__":
    entry10(tools, main, {"spec": measure_spec}, PRED, TOOLS, __file__)
