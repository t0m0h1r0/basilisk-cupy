"""#482 順 179（B の #482 7672707818。ユーザーの指示その 122 の 4。行：G2・G7 → CCD）：提供側の値に頼らない運ぶ形（歪対称）のまま、界面の制御体積の速い質量の変化を、
時間について厳密に扱う形は在るか。**案（1 つ）：`g = √m u` の歪対称の生成子 `A(θ)` を、時間について厳密に積分した物の指数で進める（Magnus の型）。** `design/482_179_skew_exact_kernel.md`。
門つき（`_template.entry12`）。
**方式（同一性）**：流すのは、この台本の中で組む、いちばん小さい模型：1 次元の周期の環（N セル）・密度の帯（重い相 1・軽い相 ε ＝ 1 ÷ 密度比）が速さ 1 で並進・運ぶ値は 2 点の平均（歪対称の形）・
  **圧力の拘束は無い**（運ばれる量 u を、与えた質量の流束で運ぶだけ）。`(m u)′ = F_{i−½}(u_{i−1} + u_i)/2 − F_{i+½}(u_i + u_{i+1})/2`。質量・流束は帯の位置の式から厳密。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。提供側の値（形 P・Pπ・案 A）の方式でもない。** 採用の提案ではない。凍結した形には入っていない。散逸は足していない。
式（文書 179.1 節）：`g = √m u` で `g′ = A(θ) g`、`A_{i,i+1} = −F_{i+½} ÷ (2√(m_i m_{i+1}))`、`A_{i+1,i} = −A_{i,i+1}`（歪対称：`|g|` は厳密に保存）。事象（帯の縁がセルの面を通る時刻）の間は、
  F は一定・m は時間の 1 次式。満ち始め・空になり終わりのセルでは `A ∝ 1/√(ε + τ)`：大きいが、**時間についての積分は、ε → 0 でも有界**（`∫ dτ/√(ε + τ) = 2(√(ε + τ) − √ε)`）。
時間の形（どれも、事象の時刻を小区間の端に入れる。区間 ＝ ステップの中の、事象で分けた 1 つ）
  MID  ：区間ごとに、中点の時刻の A の Cayley 変換（中点則。順 125 の (A1m) の、拘束なしの版）。
  MIDA ：区間を、質量の割合 (1 + δ)（δ = 1）で切って、小区間ごとに中点則（順 176 の案 C の型）。
  MAG1 ：区間ごとに `exp(Ω₁)`、`Ω₁ = ∫ A dθ`（厳密な積分）。**案の 1 段目**。
  MAG2 ：区間ごとに `exp(Ω₁ + Ω₂)`、`Ω₂ = ½ ∫∫_{θ₁ > θ₂} [A(θ₁), A(θ₂)] dθ₂ dθ₁`（厳密な 2 重の積分）。**案の 2 段目**。
  積分は、区間の両端へ向けて幅を 1/4 ずつ細かくした小さい区間（いちばん端は、区間の長さの 1e-9 倍）ごとの Gauss–Legendre（10 点）：道具の行 K1 で、閉じた式と照らす。
  〔流す前の試しでの直し（開示）：道具の行 K1 の試しで、閉じた式との差が 1.7e-02。**外れていたのは、照らす側の閉じた式**（2 つ目の式の上端の項の書き誤り：正しくは `2 arcsin(1/(1 + 2ε))`）。
   求積も、最初の下書き（変数の取り替え `θ = θ_a + L s²(3 − 2s)` の上の 48 点）から、端へ向けて細かくする形に替えた（幅 √ε の層を、点の数に依らずに拾う為）。読む行・測るだけの行は、流していない。〕
配置：N = 16、帯の幅 5.5 セル（前の縁と後ろの縁の事象の位相が、半セルずれる）、密度比 1e2・1e3・1e4・1e6。帯の位置 a ＝ 0（前の縁の事象が、始めの時刻・ステップの境）と、k/7（k = 1・3・5：事象はステップの途中）の 3 つの 2 乗平均。
  擾乱：S（滑らか：`u = sin(2π x ÷ N)`）・L（始めに、前の縁のすぐ先の、軽いセル 1 つに `u = 1`）。終わりの時刻 ＝ 1 セル進んだ時。C = 1/4・1/8・1/16・1/32・1/64。
物差し：誤差 ＝ `|g − g_参照| ÷ |g₀|`。**参照 ＝ 同じ半離散の系（2 点の平均）の、厳密な時間積分**：区間を、質量の割合 1.05 で細かく切り、小区間ごとに MAG2（道具の行 K3 で、別の族＝陰的な Runge–Kutta〔Radau・
  許容 1e-12〕と照らす）。次数：粗い側 `p₁ = log₂(e(1/4) ÷ e(1/16)) ÷ 2`、細かい側 `p₂ = log₂(e(1/16) ÷ e(1/64)) ÷ 2`。`3 × d_ref`（K3 の差）より小さい誤差は読まない。
**見込み・読み方・打ち切りの条件（流す前に固定）**
  見積もり（文書 179.2 節）：MAG1 の 1 区間の誤差の主な項は `Ω₂`。事象の在る区間では、`A` の大きい成分（`∝ √C ÷ √θ`）と、ふつうの成分（`∝ C`）の交換子で、`Ω₂ ∼ C^{1.5}`。
  事象は、1 セル進む間に O(1) 回：全体の誤差は `C^{1.5}`。大きい成分どうしの積は、交換子の中で打ち消す（同じ 1 つの因子 `1/√(m_S(θ₁) m_S(θ₂))`）。MAG2 は、その項を厳密に入れるので、残りは `C^{2.5}` 以下の項と、
  ふつうの 4 次の項。
  最小の組（見込みを固定する前に、計算した：事象の在る区間 1 つ）：`‖Ω₂‖` の次数は 1.64（見積もり 1.5）、MAG2 の 1 区間の誤差の次数は 2.72（見積もり 2.5）。事象の、硬くない側の区間では 2.89・4.21。
  P1：MAG1（密度比 1e3・擾乱 L・位置 k/7 の平均）の、C = 1/4 → 1/64 の次数（`log₂(e(1/4) ÷ e(1/64)) ÷ 4`）が、1.2 以上 1.8 以下。
  P2：MAG2（同じ升目）の `p₁`・`p₂` が、どちらも 1.8 以上。
  (あ) **判定（測るだけの行 `tab`）**：MAG2 が、全ての升目（密度比 4 つ × 擾乱 2 つ × 位置 2 種）で `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7` なら：「**在る（この模型で）**：歪対称の形のまま、質量の速い変化を、
       密度比に依らない小区間の数（事象で分けるだけ）で、時間 2 次に扱う形」。MAG1 だけで全ての升目が通るなら、「1 段目で足りる」。MAG2 に 1.7 未満の升目が在れば、その升目を並べて「届かない升目が在る」。
       次数に使う誤差が `3 × d_ref` より小さい升目は「読めない（参照）」。
  (い) 密度比への依り方：MAG2 の誤差（C = 1/16）が、密度比 1e2 → 1e6 で 10 倍より大きく増えたら：「誤差が、密度比とともに増える」と書く（次数が通っていても）。
  (う) 打ち切り：P1・P2 が 2 本とも外れたら、止める（見積もりの誤り：案の根拠が立っていない）。1 本だけ外れた時は、測るだけの行は流すが、外れを先頭に書く。道具の行が外れたら、流さない。
  (え) 保つ物の確かめ（測るだけの行 `inv`）：`|g|`（どの形も、作りから丸めまで保存：道具の行 K4）。運動量 `Σ m u = Σ √m g` の、終わりの時刻でのずれ ÷ 始めの大きさ（線は無い：数を書く）。
道具の行（`--tools`）
  (K1) 求積：`∫ dθ/√((a + bθ)(c + dθ))`（区間 [0, 1]、`a = ε`、`b = 1`、`c = 1`、`d = 0`：閉じた式 `2(√(ε + 1) − √ε)`）と、`b = 1`・`d = −1`・`c = 1 + ε`（閉じた式 `2 arcsin(1/(1 + 2ε))`）で、
       求積との差 ÷ 値 ≤ 1e-9（ε = 1e-2・1e-3・1e-6：見積もり：幅の比 4 の小さい区間の上で、`1/√(ε + θ)` は、特異点から区間の幅の 1/3 以上 離れた解析関数：10 点の誤差は 1e-10 以下）。
  (K2) 生成子：`g′ = A g` と、保存の形 `(m u)′ = T u`（2 点の平均）が同じ式：乱数の u・区間の中の時刻で、`√m (A g) + ½ ṁ u − (T u) ÷ 1` の形の差 ≤ 1e-12。質量の収支 `ṁ_i = F_{i−½} − F_{i+½}`（差 ≤ 1e-13）。
  (K3 参照) 参照：細かく切った MAG2 と、Radau（許容 1e-12）の差 ＝ `d_ref`（密度比 1e3〔位置 0・1/7・3/7・5/7〕・1e6〔位置 0・3/7〕、擾乱 L・S）。`d_ref ≤ 1e-8`（見積もり：Radau の許容 × 区間の数 × 条件 ≈ 1e-9）。
  (K4) 直交：どの形の 1 ステップの写像も、`QᵀQ − I` の最大 ≤ 1e-12（Cayley 変換・歪対称の指数は、直交）。
  (S1 感度) 物差しが次数を見る：MID（中点則・小区間なし）の誤差（密度比 1e3・擾乱 L・位置 3/7・C = 1/16）が、MAG2 の 3 倍以上。
見込み：P1・P2。ほかは測るだけの行（`tab`・`inv`）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

N = 16
B0, WB = 2.0, 5.5
CS = tuple(2.0 ** -j for j in range(2, 7))
RATIOS = (1e2, 1e3, 1e4, 1e6)
APH = (1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0)
_xg, _wg = np.polynomial.legendre.leggauss(10)
_half = [0.0] + [1e-9 * 4.0 ** j for j in range(0, 15) if 1e-9 * 4.0 ** j < 0.5] + [0.5]
_brk = np.array(_half + [1.0 - x for x in _half[-2::-1]])                    # 0 … ½ … 1：両端へ向けて細かい
SQ = np.concatenate([a + (b - a) * 0.5 * (_xg + 1.0) for a, b in zip(_brk[:-1], _brk[1:])])
WQ = np.concatenate([(b - a) * 0.5 * _wg for a, b in zip(_brk[:-1], _brk[1:])])


# ---------------------------------------------------------------- 模型
class Ring:
    def __init__(self, ratio, a):
        self.eps, self.a = 1.0 / ratio, a

    def lohi(self, t):
        return B0 + self.a + t, B0 + self.a + t + WB

    def mass(self, t):
        lo, hi = self.lohi(t)
        i = np.arange(N, dtype=float)
        ov = np.zeros(N)
        for sh in (-N, 0, N):
            ov += np.clip(np.minimum(i + 1.0, hi + sh) - np.maximum(i, lo + sh), 0.0, 1.0)
        return self.eps + (1.0 - self.eps) * ov

    def flux(self, t):
        """面 i + ½（x = i + 1）の流束の率（区間の中で一定。t は区間の中の時刻）。"""
        lo, hi = self.lohi(t)
        x = np.arange(N, dtype=float) + 1.0
        ins = np.zeros(N, bool)
        for sh in (-N, 0, N):
            ins |= (x > lo + sh) & (x < hi + sh)
        return self.eps + (1.0 - self.eps) * ins

    def events(self, t0, t1):
        out = []
        for edge in (B0 + self.a, B0 + self.a + WB):
            k = math.floor(edge + t0) + 1
            while k - edge < t1 - 1e-13:
                if k - edge > t0 + 1e-13:
                    out.append(k - edge)
                k += 1
        return sorted(out)

    def A(self, t, F):
        m = self.mass(t)
        c = -F / (2.0 * np.sqrt(m * np.roll(m, -1)))                         # A[i, i+1]
        Am = np.zeros((N, N))
        i = np.arange(N)
        Am[i, (i + 1) % N] += c
        Am[(i + 1) % N, i] -= c
        return Am

    def T(self, F):
        Tm = np.zeros((N, N))
        for i in range(N):
            Tm[i, (i - 1) % N] += 0.5 * F[(i - 1) % N]
            Tm[i, i] += 0.5 * F[(i - 1) % N] - 0.5 * F[i]
            Tm[i, (i + 1) % N] -= 0.5 * F[i]
        return Tm


def pieces(R, t0, t1):
    k = [t0] + R.events(t0, t1) + [t1]
    return list(zip(k[:-1], k[1:]))


def quad_nodes(ta, tb):
    """区間 [ta, tb] の、両端で密な求積の点と重み。"""
    L = tb - ta
    return ta + L * SQ, L * WQ


def omega(R, ta, tb, second):
    F = R.flux(0.5 * (ta + tb))
    th, w = quad_nodes(ta, tb)
    As = [R.A(t, F) for t in th]
    O1 = sum(wi * Ai for wi, Ai in zip(w, As))
    if not second:
        return O1
    O2 = np.zeros((N, N))
    S = np.zeros((N, N))                                                    # ∫_{ta}^{θ} A（累積）
    for wi, Ai in zip(w, As):
        O2 += 0.5 * wi * (Ai @ S - S @ Ai)                                  # ½ ∫ [A(θ₁), ∫^{θ₁} A] dθ₁（同じ点の分は、交換子が 0）
        S = S + wi * Ai
    return O1 + O2


def sub_ratio(R, ta, tb, delta):
    """区間を、どのセルの質量も (1 + δ) 倍より多く変わらないように切る（質量は 1 次式）。"""
    pts, x = [ta], ta
    mb = R.mass(tb)
    while x < tb - 1e-15:
        m = R.mass(x)
        rate = (mb - m) / (tb - x)
        lim = np.full(N, np.inf)
        up, dn = rate > 1e-300, rate < -1e-300
        lim[up] = delta * m[up] / rate[up]
        lim[dn] = (1.0 - 1.0 / (1.0 + delta)) * m[dn] / (-rate[dn])
        x = min(tb, x + float(lim.min()))
        pts.append(x)
    return pts


def cayley(Am, h):
    I = np.eye(N)
    return np.linalg.solve(I - 0.5 * h * Am, I + 0.5 * h * Am)


def step_map(R, t0, t1, form):
    Q = np.eye(N)
    for ta, tb in pieces(R, t0, t1):
        F = R.flux(0.5 * (ta + tb))
        if form == "MID":
            Q = cayley(R.A(0.5 * (ta + tb), F), tb - ta) @ Q
        elif form == "MIDA":
            pts = sub_ratio(R, ta, tb, 1.0)
            for xa, xb in zip(pts[:-1], pts[1:]):
                Q = cayley(R.A(0.5 * (xa + xb), F), xb - xa) @ Q
        elif form == "MAG1":
            Q = expm(omega(R, ta, tb, False)) @ Q
        elif form == "MAG2":
            Q = expm(omega(R, ta, tb, True)) @ Q
        elif form == "REF":
            pts = sub_ratio(R, ta, tb, 0.05)
            for xa, xb in zip(pts[:-1], pts[1:]):
                Q = expm(omega(R, xa, xb, True)) @ Q
        else:
            raise ValueError(form)
    return Q


def g0(R, ic):
    m = R.mass(0.0)
    if ic == "S":
        u = np.sin(2.0 * math.pi * (np.arange(N) + 0.5) / N)
    else:
        u = np.zeros(N)
        u[int(math.floor(B0 + R.a + WB - 1e-12)) + 1] = 1.0                 # 前の縁の在るセルの、1 つ先（軽いセル）
    return np.sqrt(m) * u


def run(ratio, a, ic, form, C):
    R = Ring(ratio, a)
    g = g0(R, ic)
    n0 = float(np.linalg.norm(g))
    for k in range(int(round(1.0 / C))):
        g = step_map(R, k * C, (k + 1) * C, form) @ g
    return g / n0, R


_REF = {}


def ref(ratio, a, ic):
    key = (ratio, a, ic)
    if key not in _REF:
        _REF[key] = run(ratio, a, ic, "REF", 0.25)[0]
    return _REF[key]


def radau(ratio, a, ic):
    R = Ring(ratio, a)
    g = g0(R, ic)
    n0 = float(np.linalg.norm(g))
    for ta, tb in pieces(R, 0.0, 1.0):
        F = R.flux(0.5 * (ta + tb))
        sol = solve_ivp(lambda t, y: R.A(t, F) @ y, (ta, tb), g, method="Radau", rtol=1e-12, atol=1e-14, jac=lambda t, y: R.A(t, F))
        g = sol.y[:, -1]
    return g / n0


def err(ratio, a, ic, form, C):
    return float(np.linalg.norm(run(ratio, a, ic, form, C)[0] - ref(ratio, a, ic)))


def cell(ratio, ic, form, cls):
    """誤差の並び（C ごと）。cls："0"（位置 0）か "ph"（位置 k/7 の 3 つの 2 乗平均）。"""
    poss = (0.0,) if cls == "0" else APH
    return [float(np.sqrt(np.mean([err(ratio, a, ic, form, C) ** 2 for a in poss]))) for C in CS]


TOOLS = {
    "K1": {"長さ": "該当しない：求積と閉じた式（ε = 1e-2・1e-3・1e-6）"},
    "K2": {"長さ": "N = 16、密度比 1e3、位置 3/7、区間の中の時刻 5 つ"},
    "K3 参照": {"長さ": "N = 16、密度比 1e3（位置 0・1/7・3/7・5/7）・1e6（位置 0・3/7）、擾乱 L・S、1 セル"},
    "K4": {"長さ": "N = 16、密度比 1e6、位置 3/7、C = 1/4、全てのステップ、4 つの形"},
    "S1 感度": {"長さ": "N = 16、密度比 1e3、擾乱 L、位置 3/7、C = 1/16、1 セル"},
}

TY = "1 次元の環・密度の帯の並進・2 点の平均（歪対称）の輸送・拘束なし。歪対称の生成子の、時間について厳密な積分の指数（Magnus の型）"

PRED = {
    "P1（見積もり：179.2 節。事象の在る区間の Ω₂ ∼ C^1.5）MAG1 の次数（C = 1/4 → 1/64）は、1.2 以上 1.8 以下": {
        "線": "密度比 1e3・擾乱 L・位置 k/7（k = 1・3・5）の 2 乗平均：`log₂(e(1/4) ÷ e(1/64)) ÷ 4 ∈ [1.2, 1.8]`",
        "見積もり": "A の大きい成分 ∝ √C/√θ・ふつうの成分 ∝ C の交換子の 2 重の積分 ∼ C^1.5（事象の在る区間ごと）。事象は 1 セルに O(1) 回：全体で C^1.5。幅 ±0.3 は、漸近の前の分",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻（事象の時刻ではない：位置 k/7）",
        "退化": "無い",
        "床": 1e3,                                                          # 読む量の最小（MAG1 の C = 1/64 の誤差：試しの MAG2 の 2.2e-06〔C = 1/16〕より大きい）÷ 参照の限り d_ref（試し 2.4e-09）
        "型": [TY],
        "固定": {"格子": "N = 16", "帯": "幅 5.5 セル", "運ぶ値": "2 点の平均", "拘束": "無い"},
        "軸": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]},
        "最小": {TY: {"組": "事象（満ち始めの直後・空になり終わりの直前）の区間 1 つの `‖Ω₂‖` の、区間の長さ 1/4 → 1/16 の次数（密度比 1e3。位置 1/7・5/7 の、その型の全ての事象で同じ値）",
                      "値": 1.64, "式": 1.5, "軸の値": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]}}},
        "参照": {"道具": "K3 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0]}},
        "切り方": "無い：全てのセルのノルム",
    },
    "P2（見積もり：同じ節。Ω₂ を厳密に入れると、残りは C^2.5 以下とふつうの 4 次）MAG2 の次数は、粗い側・細かい側とも 1.8 以上": {
        "線": "密度比 1e3・擾乱 L・位置 k/7 の 2 乗平均：`p₁ ≥ 1.8` かつ `p₂ ≥ 1.8`",
        "見積もり": "Magnus の 3 段目の、事象の在る区間の大きさ ∼ C^2.5（大きい成分 1 つ × ふつうの成分 2 つ）：全体で C^2.5。滑らかな区間は 4 次",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻",
        "退化": "無い",
        "床": 22.0,                                                         # 読む量の最小（MAG2 の C = 1/64 の誤差の見積もり：2.2e-06 × (1/4)^2.7 ＝ 5.3e-08）÷ 参照の限り d_ref（試し 2.4e-09）
        "型": [TY],
        "固定": {"格子": "N = 16", "帯": "幅 5.5 セル", "運ぶ値": "2 点の平均", "拘束": "無い"},
        "軸": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]},
        "最小": {TY: {"組": "同じ区間 1 つの、MAG2 の写像と厳密な写像の差の、区間の長さ 1/4 → 1/16 の次数（密度比 1e3。位置 1/7・5/7）",
                      "値": 2.72, "式": 2.5, "軸の値": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]}}},
        "参照": {"道具": "K3 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0]}},
        "切り方": "無い：全てのセルのノルム",
    },
}


def tools():
    ok = {}
    w = 0.0
    th, wq = quad_nodes(0.0, 1.0)
    for eps in (1e-2, 1e-3, 1e-6):
        v1 = float(np.sum(wq / np.sqrt((eps + th) * 1.0)))
        e1 = 2.0 * (math.sqrt(eps + 1.0) - math.sqrt(eps))
        v2 = float(np.sum(wq / np.sqrt((eps + th) * (1.0 + eps - th))))
        e2 = 2.0 * math.asin(1.0 / (1.0 + 2.0 * eps))                         # ∫₀¹ dθ/√((ε+θ)(1+ε−θ))：(ε+θ)(1+ε−θ) = ((1+2ε)/2)² − (θ − ½)²
        w = max(w, abs(v1 - e1) / e1, abs(v2 - e2) / e2)
    ok["K1"] = w <= 1e-9
    print("(K1) 求積 − 閉じた式（÷ 値）の最大 %.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    R = Ring(1e3, 3.0 / 7.0)
    rng = np.random.default_rng(1)
    w, wm = 0.0, 0.0
    for ta, tb in pieces(R, 0.0, 1.0)[:3]:
        F = R.flux(0.5 * (ta + tb))
        mdot = (R.mass(tb) - R.mass(ta)) / (tb - ta)
        wm = max(wm, float(np.abs(mdot - (np.roll(F, 1) - F)).max()))
        for fr in (0.1, 0.5, 0.9):
            t = ta + fr * (tb - ta)
            m, u = R.mass(t), rng.standard_normal(N)
            lhs = np.sqrt(m) * (R.A(t, F) @ (np.sqrt(m) * u)) + 0.5 * mdot * u        # √m g′ + ½ṁu ＝ (m u)′
            w = max(w, float(np.abs(lhs - R.T(F) @ u).max()))
    ok["K2"] = w <= 1e-12 and wm <= 1e-13
    print("(K2) `g′ = A g` と `(m u)′ = T u` の差 %.1e、質量の収支の差 %.1e  %s" % (w, wm, "当たり" if ok["K2"] else "外れ"))
    dr, outs = 0.0, []
    for ratio, poss in ((1e3, (0.0, 1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0)), (1e6, (0.0, 3.0 / 7.0))):
        for ic in ("L", "S"):
            for a in poss:
                d = float(np.linalg.norm(ref(ratio, a, ic) - radau(ratio, a, ic)))
                dr = max(dr, d)
                outs.append("%g・%s・%.2f %.1e" % (ratio, ic, a, d))
    ok["K3 参照"] = dr <= 1e-8
    print("(K3 参照) 参照（細かく切った MAG2）− Radau：%s（最大 ＝ d_ref %.1e）  %s" % ("｜".join(outs), dr, "当たり" if ok["K3 参照"] else "外れ"))
    R = Ring(1e6, 3.0 / 7.0)
    w = 0.0
    for form in ("MID", "MIDA", "MAG1", "MAG2"):
        for k in range(4):
            Q = step_map(R, k * 0.25, (k + 1) * 0.25, form)
            w = max(w, float(np.abs(Q.T @ Q - np.eye(N)).max()))
    ok["K4"] = w <= 1e-12
    print("(K4) 1 ステップの写像の `QᵀQ − I` の最大 %.1e  %s" % (w, "当たり" if ok["K4"] else "外れ"))
    e_mid, e_m2 = err(1e3, 3.0 / 7.0, "L", "MID", 1.0 / 16), err(1e3, 3.0 / 7.0, "L", "MAG2", 1.0 / 16)
    ok["S1 感度"] = e_mid >= 3.0 * e_m2
    print("(S1 感度) MID の誤差 %.3e、MAG2 の誤差 %.3e（比 %.1f）  %s" % (e_mid, e_m2, e_mid / e_m2, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    e1 = cell(1e3, "L", "MAG1", "ph")
    e2 = cell(1e3, "L", "MAG2", "ph")
    p_all = math.log(e1[0] / e1[4]) / (4.0 * math.log(2.0))
    p1, p2 = math.log(e2[0] / e2[2]) / (2.0 * math.log(2.0)), math.log(e2[2] / e2[4]) / (2.0 * math.log(2.0))
    h1, h2 = 1.2 <= p_all <= 1.8, (p1 >= 1.8 and p2 >= 1.8)
    print("P1：MAG1 の誤差 %s：次数（1/4 → 1/64）%.2f（線 [1.2, 1.8]）  %s" % ("・".join("%.3e" % x for x in e1), p_all, "当たり" if h1 else "外れ"))
    print("P2：MAG2 の誤差 %s：p₁ %.2f・p₂ %.2f（線 1.8 以上）  %s" % ("・".join("%.3e" % x for x in e2), p1, p2, "当たり" if h2 else "外れ"))
    return {keys[0]: bool(h1), keys[1]: bool(h2)}


def measure_tab():
    """測るだけ（179.3 節。読み方 (あ)(い)）：4 つの形 × 密度比 4 つ × 擾乱 2 つ × 位置 2 種（0／k/7 の平均）の、誤差（C = 1/4〜1/64）と次数 p₁・p₂。区間の数（1 ステップの平均）も。"""
    dr = 1e-8
    for ratio in RATIOS:
        for ic in ("L", "S"):
            for cls, nm in (("0", "位置 0"), ("ph", "位置 k/7 の平均")):
                print("密度比 %g・擾乱 %s・%s" % (ratio, ic, nm))
                for form in ("MID", "MIDA", "MAG1", "MAG2"):
                    e = cell(ratio, ic, form, cls)
                    if min(e[0], e[2], e[4]) < 3.0 * dr:
                        wd = "読めない（参照）"
                    else:
                        p1, p2 = math.log(e[0] / e[2]) / (2.0 * math.log(2.0)), math.log(e[2] / e[4]) / (2.0 * math.log(2.0))
                        wd = "p₁ %.2f・p₂ %.2f%s" % (p1, p2, "" if (p1 >= 1.7 and p2 >= 1.7) else "　← 1.7 未満")
                    print("    %-5s｜誤差 %s｜%s" % (form, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), wd), flush=True)
    R = Ring(1e3, 3.0 / 7.0)
    for ratio in RATIOS:
        Rr = Ring(ratio, 3.0 / 7.0)
        cnt = []
        for C in CS:
            n = int(round(1.0 / C))
            np_ = sum(len(pieces(Rr, k * C, (k + 1) * C)) for k in range(n)) / n
            na = sum(len(sub_ratio(Rr, ta, tb, 1.0)) - 1 for k in range(n) for ta, tb in pieces(Rr, k * C, (k + 1) * C)) / n
            cnt.append("%.2f／%.2f" % (np_, na))
        print("1 ステップの区間の数（MID・MAG1・MAG2）／小区間の数（MIDA）：密度比 %g：%s" % (ratio, "・".join(cnt)))
    _ = R


def measure_inv():
    """測るだけ（179.3 節。読み方 (え)）：運動量 `Σ √m g` の、終わりの時刻でのずれ ÷ 始めの `|Σ √m g|`（擾乱 S は始めの運動量が小さいので、÷ `|g₀| √(Σ m)`）。密度比 1e3・1e6、位置 3/7。"""
    for ratio in (1e3, 1e6):
        for ic in ("L", "S"):
            R = Ring(ratio, 3.0 / 7.0)
            m0, m1 = R.mass(0.0), R.mass(1.0)
            gi = g0(R, ic)
            n0 = float(np.linalg.norm(gi))
            p0 = float(np.sqrt(m0) @ gi) / n0
            sc = math.sqrt(float(m0.sum()))
            outs = []
            for form in ("MID", "MIDA", "MAG1", "MAG2", "REF"):
                vals = []
                for C in ((0.25,) if form == "REF" else (0.25, 1.0 / 16, 1.0 / 64)):
                    g = run(ratio, 3.0 / 7.0, ic, form, C)[0]
                    vals.append("%.1e" % (abs(float(np.sqrt(m1) @ g) - p0) / sc))
                outs.append("%s %s" % (form, "・".join(vals)))
            print("密度比 %g・擾乱 %s：運動量のずれ ÷ (|g₀| √Σm)（C = 1/4・1/16・1/64）：%s" % (ratio, ic, "｜".join(outs)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"tab": measure_tab, "inv": measure_inv}, PRED, TOOLS, __file__)
