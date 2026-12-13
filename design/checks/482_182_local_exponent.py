"""#482 順 182（B の #482 7676006390 の (a)。行：G2・G7 → CCD）：順 181 の形（拘束の空間の上の歪対称の生成子の、時間について厳密な積分の指数）を、**界面の近くの小さい系の指数**に置き換えても、
時間 2 次・保つ量は残るか。費用は何を数えるか。`design/482_182_local_exponent.md`。門つき（`_template.entry12`）。1 回だけ（B の判断）。
**方式（同一性）**：流すのは、順 181 と同じ半離散の系（既に在る帯の並進の模型：N = 32・波数 4・粘性 0・平らで格子にそろう帯・拘束つき・運ぶ値は両側の平均〔歪対称〕。`482_c_band_book_spec.py` の `BandA`）。
  時間の形は、この台本の中で組む。**CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。提供側の値（形 P・Pπ・案 A・案 A1）の方式でもない。** 採用の提案ではない。
  高次の面の値・帯での台の切り方・2 次元の斜めの界面・試作への組み込みには、進まない。
**段 0（B の 1 行）**：ここで使う `S = M_Z^{1/2}`・`S_I = M_II^{1/2}` は、既に在る模型の**対角の質量**（面の質量 ＝ 隣のセルの平均：低次の MAC の内積）を、拘束の零空間（か、その窓の部分）へ制限した物の対称な平方根で、
  **時間積分の座標の取り替え**だけに使う。ノート 107 の 4 節の共通の Gram（`G_Γ = R₁* ρ R₁`：再構築 `R₁` から作る密度つきの内積を、移流・粘性・圧力の射影で共有する）は、空間の作用素の作り方で、ここでは再構築も、
  新しい内積も、作用素の取り替えも無い ⇒ 凍結した路線の再開に**当たらない**（当たる所は見つからなかった）。
式（文書 182.1 節）
  節点の流れ関数の基底 `C`（4n × 2n：節点の列 c・余弦と正弦。`D C = 0`。1 つの列の台は、u の面の列 c と、v の列 c−1・c）。窓 I ＝（その区間で質量が変わる面に触れる節点の列）± w 列、E ＝ 残り。
  `Z = [Z_I, Z_E]`（`Z_I`・`Z_E` は、`C` の窓の列・残りの列を、それぞれ正規直交にした物。全体は正規直交でない）。`M_Z = Zᵀ M Z` の塊：`M_II(t)`（時間に依る）・`M_IE`・`M_EE`（時間に依らない：道具の行 T1）。
  座標：`g = T(t) y`、`T = [[S_I, S_I N], [0, Σ^{1/2}]]`、`N = M_II⁻¹ M_IE`、`Σ = M_EE − M_EI M_II⁻¹ M_IE`（`TᵀT = M_Z`）。上の塊 `g_I = S_I (y_I + N y_E)` ＝ 窓の中の循環の空間 `V_w` への M 直交の射影の座標、
  下の塊 ＝ その M 直交の補空間の座標。**`g′ = A_T g`、`A_T = T⁻ᵀ K_Z T⁻¹ + ½ (T′T⁻¹ − (T′T⁻¹)ᵀ)`**（歪対称。順 181 の `A_c` と、時間に依る直交の変換で同じ流れ）。
  **窓の塊は、窓だけの系の生成子に一致する**：`(A_T)_II = S_I⁻¹ K_II S_I⁻¹ + ½ (S_I′ S_I⁻¹ − S_I⁻¹ S_I′)`（`K_II = Z_Iᵀ K Z_I`。窓の外の量を使わない）。
時間の形（どれも、事象の時刻を区間の端に入れる。区間 `[t_a, t_b]`、`t_m` ＝ 中点）
  LOCw ：`L₂ ∘ G ∘ L₁`。`L₁` ＝ 窓の塊だけの `exp(Ω₁ + Ω₂)`（`(A_T)_II` の、`[t_a, t_m]` の上の MAG2：大きさ d ＝ 窓の次元）、`L₂` ＝ 同じ物の `[t_m, t_b]`。
          `G` ＝ 残り `R = A_T −（窓の塊）` の、`[t_a, t_b]` の上の積分の Cayley 変換 `(I − ½∫R)⁻¹ (I + ½∫R)`（全体の線形の解き 1 回に当たる）。w = 1・2。
  CAY1 ：窓が空（指数を使わない）：順 181 の座標で、`Ω₁ = ∫ A_c` の Cayley 変換。対照（局所の指数が、何を足すか）。
  MAG2 ：順 181 の形（全体の指数。`exp(Ω₁ + Ω₂)`）。対照（上の端）。 MID：順 181 の形（感度の行だけに使う）。
  どの形も、直交の写像の積（`Σ m u²` は作りから丸めまで保つ）・`u = Z y`（拘束は作りから厳密）。**G の中の、標準の解きでない部分**（補空間の質量 `Σ(t)` の平方根の、時間による変化）は、この模型では厳密な行列で作った
  （模倣）：その大きさを、測るだけの行 `cost` で出す。これを落とした形は、流していない。
配置：N = 32・波数 4。密度比 1e3・1e6。帯の位置 a ＝ 0 と、k/7（k = 1・3・5）の 3 つの 2 乗平均。擾乱 L・S。1 セル進んだ時刻。C = 1/4・1/8・1/16・1/32・1/64。
物差し：誤差 ＝ `|u − u_参照|_M(1) ÷ |u₀|_M(0)`（質量のノルム。順 181 の `|ĝ − ĝ_参照|` と同じ量：道具の行 T5 で、順 181 の記録の数を再現する）。参照 ＝ 順 181 の参照（質量の割合 1.01 の小区間ごとの MAG2）。
  道具の行 T4 参照 で、別の族・別の座標（窓の座標 `T` の Radau：許容 1e-13）と照らす。次数 `p₁ = log₂(e(1/4) ÷ e(1/16)) ÷ 2`、`p₂ = log₂(e(1/16) ÷ e(1/64)) ÷ 2`。`3 × 1e-8` より小さい誤差は読まない。
  幅の差 `δ(C) = |u_LOC1 − u_LOC2|_M(1)`（参照を使わない。幅に依る部分の次数を見る）。
**見込み・読み方・打ち切りの条件（流す前に固定。今回は、見込みの量〔LOCw・CAY1 の誤差・幅の差〕を、試しで 1 度も計算していない：B の条件。見積もりは、順 181 の記録の数と、下の式だけ）**
  見積もり（文書 182.2 節）
   (え1) なめらかな分：`G` の Cayley 変換と、`L`・`G` の分け方の誤差は、ふつうの 2 次 `K_S C²`。`K_S` の目安：一様な所の移流（1 セル進む時間に、位相 ω = sin θ）の Cayley の誤差 `C² ω³/12`、
         擾乱 L（節点の列 1 つ：波数に一様）で、エネルギーの重みつきの `ω³` の 2 乗平均の根 0.559 ⇒ `K_S ≈ 0.047`（分け方の交換子の分で、0.02〜0.2 の幅を見る）。
   (え2) 尾の分：満ち始めの方向（`1/√(ε + τ)` で大きい成分）と、窓の外との結合は、`N = M_II⁻¹ M_IE` を通る。`N` の、質量の変わる節点の行は、離散の調和な延長：1 列ごとに `e^{−κ}`、`cosh κ = 1 + k̃²/2`、
         `k̃ = 2 sin(π/8)`（波数 4・N = 32）⇒ κ = 0.750：`e^{−κ w}` ＝ 0.47（w = 1）・0.22（w = 2）。この結合と、窓の塊の大きい成分の交換子は、Strang の並びでは 1 次の項が区間の両端で消え、`C^1.5` が残る
         （MAG1 の欠けと同じ型）。大きさの上の目安 ＝ `e^{−κ w} ×`（順 181 の記録の MAG1 の誤差）。
   (え3) 合わせ：`e_LOCw(C) ≈ K_S C² + θ_w e_MAG1(C) + e_MAG2(C)`、`0 ≤ θ_w ≤ e^{−κ w}`。順 181 の記録（密度比 1e3・擾乱 L・位置 0：MAG1 1.158e-02・4.162e-03・1.412e-03・4.527e-04・1.367e-04、
         MAG2 1.974e-04・…・9.817e-08）と `K_S = 0.047`・`θ_2 = 0.22` を入れると 5.4e-03・1.65e-03・4.9e-04・1.46e-04・4.1e-05（p₁ 1.73・p₂ 1.79）。`θ_2 = 0` なら 2.9e-03・…・1.1e-05（p₁・p₂ 2.0）。
         密度比 1e6（MAG1 1.418e-02・…・2.818e-04）では、同じ式で p₁ 1.61・p₂ 1.57（`θ_2 = 0.22`）〜 2.0（`θ_2 = 0`）：**1.7 の線をまたぐ**。
   (え4) 予想する語（流す前の書き置き）：(i) か (ii)。密度比 1e3 では通る見込み、1e6 と、細かい刻みでは、尾の分（`C^1.5`）が見えれば (ii)：どちらかと言えば (ii) の向き。
  P1（次数）：LOC2（密度比 1e3・擾乱 L・位置 0）の `p₁`・`p₂` が、どちらも 1.6 以上（見積もり 1.73〜2.0）。
  P2（大きさ）：同じ升目の LOC2 の誤差（C = 1/16）が、2.5e-05 以上・1.5e-03 以下（見積もり：`K_S C²` だけなら 0.8e-04〜8e-04〔`K_S` 0.02〜0.2〕、尾の上の目安 3.1e-04 を足して 1.1e-03 まで。
       下の線 ＝ 下の端 ÷ 3、上の線 ＝ MAG1 の記録 1.41e-03 の程度：**全体の指数〔MAG2：4.9e-06〕の 5 倍以上 悪く、局所の指数を使わない形より良い**、という見積もり）。
  (あ) **できあがりの語（B の 4 つ。測るだけの行 `tab`）**。升目 ＝ 密度比 2 × 擾乱 2 × 位置 2 種の 8 つ。幅 w が升目で「通る」＝ `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7`（順 181 の (あ) と同じ線）。
       升目で「尾が見えない」＝ 幅の差 δ の `p₂ ≥ 1.7`、または `δ(1/64) ≤ 0.3 × e_LOC2(1/64)`。上から順に当てる：
       読めた升目が半分より少ない →「**(iv) 読めない**」。
       2 つの幅とも、全ての升目で通り、かつ、全ての升目で尾が見えない →「**(i) 局所でも立つ**（この範囲で）」。
       2 つの幅とも、半分より多い升目で通らない →「**(iii) 局所では立たない**」：何が崩れるか（通らない升目の `p₁`・`p₂` を、CAY1・MAG1 の記録と並べる）を記録して**止める**（B の打ち切り）。
       LOC2 が、少なくとも片方の密度比の 4 升目の全てで通る →「**(ii) 立つが、帯の幅か費用が、密度比・刻みとともに増える**」：どれか（幅：LOC1 が通らない升目／密度比：1e6 だけ通らない升目／
       刻み：尾が見える升目）を並べる。
       どれでもない →「そのほか：升目を並べる（語は付けない）」。
  (い) 保つ量・失う量（同じ行）：`Σ m u²`・拘束（作りから：道具の行 T6 と、終わりの値で確かめる）、運動量（u の 2 組の `1_bᵀ M u` のずれ ÷ `|v_b|`：順 181 と同じ量）を、形ごとに並べる。線は無い（測るだけ）。
       運動量を戻す直交の補正 H（順 181）は、流さない。
  (う) 数える物（測るだけの行 `cost`）：1 ステップあたりの、全体の解き（G）の回数・局所の系の大きさ d と指数の回数・求積の点の数、全体の形（MAG2）の指数の大きさ。`G` の標準でない部分の大きさ
       `‖Σ(t_b)^{1/2} Σ(t_a)^{-1/2} − I‖₂`（a = 0 の 1 セル）。
  (お) 並べるだけ（`tab` の終わり）：密度比 1e3・擾乱 L・位置 0 の、C = 1/4〜1/32 の誤差を、案 A1 の Ploc・形 P の記録の数と（半離散の系が違う：優劣の判定にしない）。
  (か) 打ち切り：P1・P2 が 2 本とも外れても、`tab` は 1 回 流して記録する（B の求めは 4 つの語のどれか）。道具の行が外れたら、流さない。取り直しは、しない。
道具の行（`--tools`）
  (T1) 基底：`D C = 0`（≤ 1e-9 × 大きさ）、`C` の階数 ＝ 拘束の空間の次元（64）。窓が、質量の変わる面を覆う：`M_IE`・`M_EE` が時間に依らない（密度比 1e3・位置 3/7・w = 1・2 の全ての区間：≤ 1e-12 × 大きさ）。
  (T2) 生成子：`A_T` は歪対称（≤ 1e-9 × 大きさ）。`(T y)′ = T′ y + T y′`（`y′` は y の式から）が `A_T T y` に一致（≤ 1e-8 × 大きさ）。`T′` の式が、中心差分（幅 1e-6）に一致（≤ 1e-5 × 大きさ）。
       `(A_T)_II` が、窓だけの系の生成子に一致（≤ 1e-9 × 大きさ）。
  (T3) 窓 ＝ 全て：窓の塊の生成子が、順 181 の `A_c` を、時間に依らない直交の行列で写した物に一致（≤ 1e-8 × 大きさ）。
  (T4 参照) 窓の座標の Radau（`g′ = A_T g`。許容 1e-13）と、順 181 の参照の差（質量のノルム）≤ 1e-8（見積もり：順 181 の記録 K3 で 1.6e-09〜2.6e-09）。密度比 1e3・1e6、位置 0・3/7、w = 1・2、擾乱 L・S。
  (T5) 答えの分かっている行：この台本の物差しで、順 181 の記録（密度比 1e3・擾乱 L・位置 0 の MAG2：C = 1/4 で 1.974e-04、1/16 で 4.915e-06）を、1％ 以内で再現する。
  (T6) 直交・拘束：LOCw の 1 区間の写像の `UᵀU − I` ≤ 1e-11、u の座標の写像 P について `D P Z` ≤ 1e-9 × 大きさ、`(P Z)ᵀ M(t_b) (P Z) = Zᵀ M(t_a) Z`（≤ 1e-9 × 大きさ）。密度比 1e6・位置 3/7・C = 1/4 の全ての区間・w = 1・2。
  (S1 感度) 物差しが次数を見る：MID の誤差（密度比 1e3・擾乱 L・位置 0・C = 1/16）が、MAG2 の 3 倍以上（順 181 の記録：5.196e-02 と 4.915e-06）。
見込み：P1・P2。ほかは測るだけの行（`tab`・`cost`）。
"""
from __future__ import annotations

import importlib.util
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


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M181 = _load("m181_182", "482_181_skew_constrained.py")
Sys, omega, ref_map, g0 = M181.Sys, M181.omega, M181.ref_map, M181.g0
CS, APH, SQ, WQ = M181.CS, M181.APH, M181.SQ, M181.WQ
WS = (1, 2)
FORMS = ("CAY1", "LOC1", "LOC2", "MAG2")
DREF = 1e-8
LG2 = 2.0 * math.log(2.0)


def curl_basis(B):
    """節点の流れ関数の基底（4n × 2n）。列 2c・2c+1 ＝ 節点の列 c の余弦・正弦。"""
    md = B.md
    n, m = md.n, md.m
    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cols = []
    for c in range(n):
        for fn in (np.cos, np.sin):
            psi = np.where(I == c, 1.0, 0.0) * fn(2 * math.pi * m * J / n)
            cols.append(md.coords((np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h))
    return np.array(cols).T


def _sqrt_parts(Mm, Md):
    """対称な正定値 `Mm` の平方根 S・逆 S⁻¹・時間微分 S′（`S S′ + S′ S = Md`）・`Mm⁻¹`。"""
    lam, Q = np.linalg.eigh(Mm)
    r = np.sqrt(lam)
    S = (Q * r[None, :]) @ Q.T
    Si = (Q / r[None, :]) @ Q.T
    Sd = Q @ ((Q.T @ Md @ Q) / (r[:, None] + r[None, :])) @ Q.T
    return S, Si, Sd, (Q / lam[None, :]) @ Q.T


class Win:
    """区間 `[ta, tb]` の窓（幅 w。None ＝ 全て）の系。"""

    def __init__(self, Sy, Cb, ta, tb, w, rt=None):
        md, K, _KZ, _MZd = rt if rt is not None else Sy.rates(ta, tb)
        n = Sy.n
        self.Sy, self.md = Sy, md
        act = np.abs(md) > 1e-9 * float(np.abs(md).max())
        cmax = float(np.abs(Cb).max())
        self.nodes = [c for c in range(n) if float(np.abs(Cb[act][:, 2 * c:2 * c + 2]).max()) > 1e-9 * cmax]
        if w is None:
            self.win = list(range(n))
        else:
            self.win = sorted({(c + j) % n for c in self.nodes for j in range(-w, w + 1)})
        inw = np.zeros(n, bool)
        inw[self.win] = True
        cI = np.repeat(inw, 2)
        self.ZI = np.linalg.qr(Cb[:, cI])[0]
        self.d = self.ZI.shape[1]
        self.ZE = np.linalg.qr(Cb[:, ~cI])[0] if (~cI).any() else np.zeros((4 * n, 0))
        self.ne = self.ZE.shape[1]
        self.Z = np.hstack([self.ZI, self.ZE])
        self.nz = self.d + self.ne
        self.Zp = np.linalg.solve(self.Z.T @ self.Z, self.Z.T)
        self.KZ = self.Z.T @ K @ self.Z
        self.KII = self.KZ[:self.d, :self.d]
        m0 = Sy.mass(ta)
        self.MIE = (self.ZI.T * m0[None, :]) @ self.ZE
        self.MEE = (self.ZE.T * m0[None, :]) @ self.ZE
        self.MIId = (self.ZI.T * md[None, :]) @ self.ZI
        self._last = None

    def MII(self, t):
        return (self.ZI.T * self.Sy.mass(t)[None, :]) @ self.ZI

    def AII(self, t):
        """窓だけの系の生成子（窓の外の量を使わない）。"""
        _S, Si, Sd, _Mi = _sqrt_parts(self.MII(t), self.MIId)
        return Si @ self.KII @ Si + 0.5 * (Sd @ Si - Si @ Sd)

    def tco(self, t):
        """窓の座標：`T`・`T⁻¹`・`A_T`・`T′`。"""
        if self._last is not None and self._last[0] == t:
            return self._last[1]
        d, ne = self.d, self.ne
        SI, SIi, SId, MIIi = _sqrt_parts(self.MII(t), self.MIId)
        if ne == 0:
            T, Ti, Td = SI, SIi, SId
        else:
            N = MIIi @ self.MIE
            Sig = self.MEE - self.MIE.T @ N
            SE, SEi, SEd, _ = _sqrt_parts(0.5 * (Sig + Sig.T), N.T @ self.MIId @ N)
            Zr = np.zeros((ne, d))
            T = np.block([[SI, SI @ N], [Zr, SE]])
            Ti = np.block([[SIi, -N @ SEi], [Zr, SEi]])
            Td = np.block([[SId, SId @ N - SIi @ self.MIId @ N], [Zr, SEd]])
        X = Td @ Ti
        A = Ti.T @ self.KZ @ Ti + 0.5 * (X - X.T)
        self._last = (t, (T, Ti, A, Td))
        return self._last[1]


def mag2(Afun, xa, xb, d):
    """`[xa, xb]` の上の `Ω₁`・`Ω₁ + Ω₂`（順 181 の `omega` と同じ求積）。"""
    L = xb - xa
    acc = np.zeros((d, d))
    O2 = np.zeros((d, d))
    for s_, w_ in zip(SQ, WQ):
        A = Afun(xa + L * s_)
        O2 += 0.5 * (L * w_) * (A @ acc - acc @ A)
        acc = acc + (L * w_) * A
    return acc, acc + O2


def cay(O):
    I = np.eye(O.shape[0])
    return np.linalg.solve(I - 0.5 * O, I + 0.5 * O)


def loc_piece(Wn, ta, tb):
    """LOCw の 1 区間：u の座標の写像 P と、座標 g での直交の写像 U。"""
    d, nz = Wn.d, Wn.nz
    tm = 0.5 * (ta + tb)
    U1 = expm(mag2(Wn.AII, ta, tm, d)[1])
    U2 = expm(mag2(Wn.AII, tm, tb, d)[1])
    L = tb - ta
    OR = np.zeros((nz, nz))
    for s_, w_ in zip(SQ, WQ):
        OR += (L * w_) * Wn.tco(ta + L * s_)[2]
    OR[:d, :d] = 0.0
    U = cay(OR)
    U[:, :d] = U[:, :d] @ U1
    U[:d, :] = U2 @ U[:d, :]
    T0 = Wn.tco(ta)[0]
    Ti1 = Wn.tco(tb)[1]
    return Wn.Z @ Ti1 @ U @ T0 @ Wn.Zp, U


def s_pair(Sy, t):
    lam, Q = Sy.sq(t)
    r = np.sqrt(lam)
    return (Q * r[None, :]) @ Q.T, (Q / r[None, :]) @ Q.T


def to_u(Sy, ta, tb, U):
    """順 181 の座標の直交の写像 U を、u の座標の写像へ。"""
    return Sy.Z @ s_pair(Sy, tb)[1] @ U @ s_pair(Sy, ta)[0] @ Sy.Z.T


def u0_of(Sy, ic):
    return Sy.Z @ s_pair(Sy, 0.0)[1] @ g0(Sy, ic)


def mnorm(Sy, t, v):
    return float(np.sqrt(v @ (Sy.mass(t) * v)))


_RUN = {}


def run_key(ratio, a, Cs=CS, loc=True):
    """(ratio, a)：参照（1 セル）と、形ごと・C ごと・擾乱ごとの、終わりの u。"""
    Sy = Sys(ratio, a)
    Cb = curl_basis(Sy.B)
    nu = 4 * Sy.n
    I = np.eye(Sy.nz)
    out = {"u0": {ic: u0_of(Sy, ic) for ic in ("L", "S")}}
    Ur = I.copy()
    for k in range(4):
        Ur = ref_map(Sy, k * 0.25, (k + 1) * 0.25) @ Ur
    Pr = to_u(Sy, 0.0, 1.0, Ur)
    out["ref"] = {ic: Pr @ out["u0"][ic] for ic in ("L", "S")}
    forms = ("MID", "CAY1", "MAG2") + (tuple("LOC%d" % w for w in WS) if loc else ())
    for C in Cs:
        n = int(round(1.0 / C))
        acc = {f: np.eye(nu) for f in forms}
        for k in range(n):
            for ta, tb in Sy.pieces(k * C, (k + 1) * C):
                rt = Sy.rates(ta, tb)
                S0, Si1 = s_pair(Sy, ta)[0], s_pair(Sy, tb)[1]
                Am = Sy.Ac(0.5 * (ta + tb), rt[2], rt[3])
                O1, O12 = omega(Sy, ta, tb, True, rt=rt)
                for f, U in (("MID", cay((tb - ta) * Am)), ("CAY1", cay(O1)), ("MAG2", expm(O12))):
                    acc[f] = (Sy.Z @ Si1 @ U @ S0 @ Sy.Z.T) @ acc[f]
                if loc:
                    for w in WS:
                        acc["LOC%d" % w] = loc_piece(Win(Sy, Cb, ta, tb, w, rt=rt), ta, tb)[0] @ acc["LOC%d" % w]
        for f in forms:
            for ic in ("L", "S"):
                out[(f, C, ic)] = acc[f] @ out["u0"][ic]
    return out


def _job(arg):
    key, Cs, loc = arg
    return key, run_key(key[0], key[1], Cs, loc)


def many(keys, Cs=CS, loc=True):
    import multiprocessing as mp
    keys = [k for k in dict.fromkeys(keys) if k not in _RUN]
    if keys:
        with mp.get_context("fork").Pool(min(8, len(keys))) as pool:
            for k, v in pool.imap_unordered(_job, [(k, Cs, loc) for k in keys], chunksize=1):
                _RUN[k] = v
    return _RUN


def err(ratio, a, form, C, ic):
    r = _RUN[(ratio, a)]
    return mnorm(Sys(ratio, a), 1.0, r[(form, C, ic)] - r["ref"][ic])


def cell(ratio, ic, form, cls):
    poss = (0.0,) if cls == "0" else APH
    return [float(np.sqrt(np.mean([err(ratio, a, form, C, ic) ** 2 for a in poss]))) for C in CS]


def cell_delta(ratio, ic, cls):
    poss = (0.0,) if cls == "0" else APH
    return [float(np.sqrt(np.mean([mnorm(Sys(ratio, a), 1.0, _RUN[(ratio, a)][("LOC1", C, ic)] - _RUN[(ratio, a)][("LOC2", C, ic)]) ** 2 for a in poss]))) for C in CS]


def orders(e):
    return math.log(e[0] / e[2]) / LG2, math.log(e[2] / e[4]) / LG2


def radau_T(arg):
    """別の族・別の座標の照らし：窓の座標の `g′ = A_T g` を Radau（許容 1e-13）で 1 セル。"""
    ratio, a, w, ic = arg
    Sy = Sys(ratio, a)
    Cb = curl_basis(Sy.B)
    u = u0_of(Sy, ic)
    for ta, tb in Sy.pieces(0.0, 1.0):
        Wn = Win(Sy, Cb, ta, tb, w)
        g = Wn.tco(ta)[0] @ (Wn.Zp @ u)
        g = solve_ivp(lambda t, y: Wn.tco(t)[2] @ y, (ta, tb), g, method="Radau", rtol=1e-13, atol=1e-15, jac=lambda t, y: Wn.tco(t)[2]).y[:, -1]
        u = Wn.Z @ (Wn.tco(tb)[1] @ g)
    return arg, u


TOOLS = {
    "T1": {"長さ": "N = 32、密度比 1e3、位置 3/7、C = 1/4 の全ての区間、区間の中の時刻 3 つ、w = 1・2"},
    "T2": {"長さ": "N = 32、密度比 1e3、位置 3/7、C = 1/4 の全ての区間、区間の中の時刻 3 つ、w = 1・2"},
    "T3": {"長さ": "N = 32、密度比 1e3、位置 3/7、1 セルの全ての区間、区間の中の時刻 3 つ"},
    "T4 参照": {"長さ": "N = 32、密度比 1e3・1e6、位置 0・3/7、w = 1・2、擾乱 L・S、1 セル"},
    "T5": {"長さ": "N = 32、密度比 1e3、位置 0、擾乱 L、C = 1/4・1/16、1 セル"},
    "T6": {"長さ": "N = 32、密度比 1e6、位置 3/7、C = 1/4 の全ての区間、w = 1・2"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、擾乱 L、位置 0、C = 1/16、1 セル"},
}

TY = "帯の並進の模型（N = 32・拘束つき・両側の平均〔歪対称〕）。窓の中の循環の部分空間の上の指数（MAG2）と、残りの Cayley 変換の、対称な並び（LOCw）"
_FIX = {"格子": "N = 32・波数 4", "帯": "幅 N/4", "運ぶ値": "両側の平均", "拘束": "在る（離散の発散 0）", "窓の幅": "質量の変わる節点の列 ± 2 列（LOC2）", "求積": "順 181 と同じ（両端へ細かくした Gauss–Legendre）"}
_NOMIN = "該当しない：B の条件（#482 7676006390）で、今回は、見込みの量を、固定の前に試しで計算しない。見積もりは、順 181 の記録の数（MAG1・MAG2 の誤差）と、台本の頭の式 (え1)〜(え3) だけ"

PRED = {
    "P1（見積もり：(え3)。なめらかな分 K_S C² と、尾の分 θ_w e_MAG1 の和）LOC2 の次数は、粗い側・細かい側とも 1.6 以上": {
        "線": "密度比 1e3・擾乱 L・位置 0：LOC2 の `p₁ ≥ 1.6` かつ `p₂ ≥ 1.6`",
        "見積もり": "`K_S = 0.047`・`θ_2 = 0.22`（上の目安）で p₁ 1.73・p₂ 1.79、`θ_2 = 0` で 2.0。順 181 の記録（MAG1・MAG2 の誤差）を式 (え3) に入れた数",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻（位置 0：事象がステップの境・始めと終わりの時刻に在る配置。事象がステップの中に在る位置 k/7 は、測るだけの行 `tab` で並べる）",
        "退化": "誤差が `3 × 1e-8` より小さい時は読めない（外れと数える）",
        "床": 500.0,                                                        # 読む量の最小（見積もり：C = 1/64 で 1.1e-05 以上）÷ 参照の限り（T4 参照 の線 1e-8）の、半分
        "型": [TY],
        "固定": dict(_FIX),
        "軸": {"密度比": [1e3], "位置": [0.0]},
        "最小": {TY: _NOMIN},
        "参照": {"道具": "T4 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 3.0 / 7.0]}},
        "切り方": "無い：拘束の空間の全ての成分のノルム（窓は、形の作りで、読む量の切り方ではない）",
    },
    "P2（見積もり：(え1)(え2)）LOC2 の誤差（C = 1/16）は、2.5e-05 以上・1.5e-03 以下": {
        "線": "密度比 1e3・擾乱 L・位置 0・C = 1/16：`2.5e-05 ≤ e_LOC2 ≤ 1.5e-03`",
        "見積もり": "`K_S C²`（`K_S` 0.02〜0.2）＝ 0.8e-04〜8e-04、尾の上の目安 `0.22 × 1.412e-03 = 3.1e-04`。下の線 ＝ 下の端 ÷ 3、上の線 ＝ 上の端の和 1.1e-03 の 1.4 倍（順 181 の記録の MAG1 1.412e-03 の程度）",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻（P1 と同じ配置）",
        "退化": "無い（誤差そのものの大きさ）",
        "床": 2500.0,                                                       # 下の線 2.5e-05 ÷ 参照の限り 1e-8
        "型": [TY],
        "固定": dict(_FIX),
        "軸": {"密度比": [1e3], "位置": [0.0]},
        "最小": {TY: _NOMIN},
        "参照": {"道具": "T4 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 3.0 / 7.0]}},
        "切り方": "無い：拘束の空間の全ての成分のノルム",
    },
}


def tools():
    import multiprocessing as mp
    ok = {}
    Sy = Sys(1e3, 3.0 / 7.0)
    Cb = curl_basis(Sy.B)
    rng = np.random.default_rng(3)
    sv = np.linalg.svd(Cb, compute_uv=False)
    rank = int((sv > 1e-8 * sv[0]).sum())
    dc = float(np.abs(Sy.B.D @ Cb).max()) / float(np.abs(Cb).max())
    w1 = 0.0
    w2a = w2b = w2c = w2d = 0.0
    nodes = []
    for k in range(4):
        for ta, tb in Sy.pieces(k * 0.25, (k + 1) * 0.25):
            rt = Sy.rates(ta, tb)
            for w in WS:
                Wn = Win(Sy, Cb, ta, tb, w, rt=rt)
                if w == 1:
                    nodes.append("%s→窓 %d 列" % ("・".join(str(c) for c in Wn.nodes), len(Wn.win)))
                MZd = (Wn.Z.T * rt[0][None, :]) @ Wn.Z
                for f in (0.1, 0.5, 0.9):
                    t = ta + f * (tb - ta)
                    m = Sy.mass(t)
                    sc = float(np.abs(Wn.MEE).max())
                    w1 = max(w1, float(np.abs((Wn.ZI.T * m[None, :]) @ Wn.ZE - Wn.MIE).max()) / sc, float(np.abs((Wn.ZE.T * m[None, :]) @ Wn.ZE - Wn.MEE).max()) / sc)
                    T, Ti, A, Td = Wn.tco(t)
                    w2a = max(w2a, float(np.abs(A + A.T).max()) / float(np.abs(A).max()))
                    y = rng.standard_normal(Wn.nz)
                    MZ = (Wn.Z.T * m[None, :]) @ Wn.Z
                    yd = np.linalg.solve(MZ, (Wn.KZ - 0.5 * MZd) @ y)
                    lhs = Td @ y + T @ yd
                    w2b = max(w2b, float(np.abs(lhs - A @ (T @ y)).max()) / float(np.abs(lhs).max()))
                    dl = 1e-6 * (tb - ta)
                    Wn._last = None
                    fd = (Wn.tco(t + dl)[0] - Wn.tco(t - dl)[0]) / (2.0 * dl)
                    w2c = max(w2c, float(np.abs(fd - Td).max()) / float(np.abs(Td).max()))
                    AI = Wn.AII(t)
                    w2d = max(w2d, float(np.abs(A[:Wn.d, :Wn.d] - AI).max()) / float(np.abs(AI).max()))
    ok["T1"] = dc <= 1e-9 and rank == Sy.nz and w1 <= 1e-12
    print("(T1) `D C`（÷ 大きさ）%.1e、`C` の階数 %d（拘束の空間の次元 %d）、`M_IE`・`M_EE` の時間による変化（÷ 大きさ）%.1e。質量の変わる節点の列（w = 1 の窓）：%s  %s" % (
        dc, rank, Sy.nz, w1, "｜".join(nodes), "当たり" if ok["T1"] else "外れ"), flush=True)
    ok["T2"] = w2a <= 1e-9 and w2b <= 1e-8 and w2c <= 1e-5 and w2d <= 1e-9
    print("(T2) `A_T + A_Tᵀ`（÷ 大きさ）%.1e、`(T y)′` と `A_T T y` の差 %.1e、`T′` と中心差分の差 %.1e、`(A_T)_II` と窓だけの系の生成子の差 %.1e  %s" % (
        w2a, w2b, w2c, w2d, "当たり" if ok["T2"] else "外れ"), flush=True)
    w3, w3q = 0.0, 0.0
    for ta, tb in Sy.pieces(0.0, 1.0):
        rt = Sy.rates(ta, tb)
        Wa = Win(Sy, Cb, ta, tb, None, rt=rt)
        Qc = Sy.Z.T @ Wa.ZI
        w3q = max(w3q, float(np.abs(Qc.T @ Qc - np.eye(Sy.nz)).max()))
        for f in (0.1, 0.5, 0.9):
            t = ta + f * (tb - ta)
            A181 = Sy.Ac(t, rt[2], rt[3])
            AI = Wa.AII(t)
            w3 = max(w3, float(np.abs(Qc.T @ A181 @ Qc - AI).max()) / float(np.abs(AI).max()))
    ok["T3"] = w3 <= 1e-8 and w3q <= 1e-10 and Wa.d == Sy.nz
    print("(T3) 窓 ＝ 全て（次元 %d）：窓の塊の生成子 − 写した `A_c`（÷ 大きさ）%.1e、写す行列の直交性 %.1e  %s" % (Wa.d, w3, w3q, "当たり" if ok["T3"] else "外れ"), flush=True)
    keys = [(1e3, 0.0), (1e3, 3.0 / 7.0), (1e6, 0.0), (1e6, 3.0 / 7.0)]
    with mp.get_context("fork").Pool(8) as pool:
        refs = dict(pool.imap_unordered(_job, [((1e3, 0.0), (0.25, 1.0 / 16), False)] + [(k, (), False) for k in keys[1:]], chunksize=1))
        jobs = [(1e3, 0.0, 2, "L"), (1e3, 0.0, 1, "S"), (1e3, 3.0 / 7.0, 1, "L"), (1e3, 3.0 / 7.0, 2, "S"), (1e6, 0.0, 2, "L"), (1e6, 0.0, 1, "S"), (1e6, 3.0 / 7.0, 2, "L"), (1e6, 3.0 / 7.0, 1, "S")]
        rad = dict(pool.imap_unordered(radau_T, jobs, chunksize=1))
    dr, outs = 0.0, []
    for (ratio, a, w, ic), u in rad.items():
        d = mnorm(Sys(ratio, a), 1.0, u - refs[(ratio, a)]["ref"][ic])
        dr = max(dr, d)
        outs.append("%g・%.2f・w%d・%s %.1e" % (ratio, a, w, ic, d))
    ok["T4 参照"] = dr <= DREF
    print("(T4 参照) 窓の座標の Radau − 順 181 の参照（密度比・位置・幅・擾乱）：%s（最大 %.1e。線 1e-8）  %s" % ("｜".join(sorted(outs)), dr, "当たり" if ok["T4 参照"] else "外れ"), flush=True)
    r0 = refs[(1e3, 0.0)]
    S0 = Sys(1e3, 0.0)
    e4, e16 = (mnorm(S0, 1.0, r0[("MAG2", C, "L")] - r0["ref"]["L"]) for C in (0.25, 1.0 / 16))
    ok["T5"] = abs(e4 / 1.974e-04 - 1.0) <= 0.01 and abs(e16 / 4.915e-06 - 1.0) <= 0.01
    print("(T5) この台本の物差しでの MAG2 の誤差（密度比 1e3・擾乱 L・位置 0）：C = 1/4 %.3e（順 181 の記録 1.974e-04）、1/16 %.3e（記録 4.915e-06）  %s" % (e4, e16, "当たり" if ok["T5"] else "外れ"), flush=True)
    S6 = Sys(1e6, 3.0 / 7.0)
    C6 = curl_basis(S6.B)
    w6a = w6b = w6c = 0.0
    for k in range(4):
        for ta, tb in S6.pieces(k * 0.25, (k + 1) * 0.25):
            rt = S6.rates(ta, tb)
            for w in WS:
                Wn = Win(S6, C6, ta, tb, w, rt=rt)
                P, U = loc_piece(Wn, ta, tb)
                w6a = max(w6a, float(np.abs(U.T @ U - np.eye(Wn.nz)).max()))
                PZ = P @ Wn.Z
                w6b = max(w6b, float(np.abs(S6.B.D @ PZ).max()) / float(np.abs(S6.B.D).max()))
                Ma = (Wn.Z.T * S6.mass(ta)[None, :]) @ Wn.Z
                Mb = (PZ.T * S6.mass(tb)[None, :]) @ PZ
                w6c = max(w6c, float(np.abs(Mb - Ma).max()) / float(np.abs(Ma).max()))
    ok["T6"] = w6a <= 1e-11 and w6b <= 1e-9 and w6c <= 1e-9
    print("(T6) LOCw の 1 区間の写像：`UᵀU − I` %.1e、`D P Z`（÷ 大きさ）%.1e、`(PZ)ᵀM(t_b)(PZ) − ZᵀM(t_a)Z`（÷ 大きさ）%.1e  %s" % (w6a, w6b, w6c, "当たり" if ok["T6"] else "外れ"), flush=True)
    e_mid = mnorm(S0, 1.0, r0[("MID", 1.0 / 16, "L")] - r0["ref"]["L"])
    ok["S1 感度"] = e_mid >= 3.0 * e16
    print("(S1 感度) MID の誤差 %.3e、MAG2 の誤差 %.3e（比 %.1f）  %s" % (e_mid, e16, e_mid / e16, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def main():
    keys = list(PRED)
    many([(1e3, 0.0)])
    e = cell(1e3, "L", "LOC2", "0")
    em = cell(1e3, "L", "MAG2", "0")
    if min(e[0], e[2], e[4]) < 3.0 * DREF:
        h1, wd = False, "読めない（参照）"
    else:
        p1, p2 = orders(e)
        h1 = p1 >= 1.6 and p2 >= 1.6
        wd = "p₁ %.2f・p₂ %.2f（線 1.6 以上）" % (p1, p2)
    print("P1：LOC2 の誤差（密度比 1e3・擾乱 L・位置 0。C = 1/4〜1/64）%s：%s  %s" % ("・".join("%.3e" % x for x in e), wd, "当たり" if h1 else "外れ"))
    h2 = 2.5e-05 <= e[2] <= 1.5e-03
    print("P2：LOC2 の誤差（C = 1/16）%.3e（線 2.5e-05 以上・1.5e-03 以下。同じ升目の MAG2 は %.3e）  %s" % (e[2], em[2], "当たり" if h2 else "外れ"))
    return {keys[0]: bool(h1), keys[1]: bool(h2)}


REC_A1 = (1.211e-03, 2.995e-04, 7.666e-05, 2.115e-05)     # 記録：`design/482_177_cross_check.md` の 177.11 節の表（帯の位置 0・縁の近く・密度比 1e3：案 A1 の Ploc）
REC_P = (1.664e-03, 6.142e-04, 2.939e-04, 1.588e-04)      # 記録：同じ文書の 177.1 節（形 P。帯の位置 0・縁の近く・密度比 1e3）
REC_MAG1 = {(1e3, "L", "0"): (1.52, 1.68), (1e3, "L", "ph"): (1.62, 1.65), (1e3, "S", "0"): (1.54, 1.70), (1e3, "S", "ph"): (1.52, 1.62),
            (1e6, "L", "0"): (1.38, 1.45), (1e6, "L", "ph"): (1.53, 1.56), (1e6, "S", "0"): (1.41, 1.46), (1e6, "S", "ph"): (1.43, 1.45)}    # 記録：順 181 の `tab`（MAG1 の p₁・p₂）


def measure_tab():
    """測るだけ（182.3 節。読み方 (あ)(い)(お)）：形 4 つ × 密度比 1e3・1e6 × 擾乱 2 つ × 位置 2 種の、誤差（C = 1/4〜1/64）・次数・全体の形との比、幅の差 δ。保つ量。できあがりの語。記録との並べ。"""
    many([(r, a) for r in (1e3, 1e6) for a in (0.0,) + APH])
    cells = [(ratio, ic, cls) for ratio in (1e3, 1e6) for ic in ("L", "S") for cls in ("0", "ph")]
    res = {}
    for ratio, ic, cls in cells:
        print("密度比 %g・擾乱 %s・%s" % (ratio, ic, "位置 0" if cls == "0" else "位置 k/7 の平均"))
        em = cell(ratio, ic, "MAG2", cls)
        row = {}
        for form in FORMS:
            e = cell(ratio, ic, form, cls)
            if min(e[0], e[2], e[4]) < 3.0 * DREF:
                row[form] = None
                wd = "読めない（参照）"
            else:
                row[form] = orders(e)
                wd = "p₁ %.2f・p₂ %.2f%s" % (row[form][0], row[form][1], "" if min(row[form]) >= 1.7 else "　← 1.7 未満")
            row[form + "e"] = e
            print("    %-5s｜誤差 %s｜%s｜MAG2 との比 %s" % (form, "・".join("%.3e%s" % (x, "*" if x < 3.0 * DREF else "") for x in e), wd, "・".join("%.1f" % (x / y) for x, y in zip(e, em))), flush=True)
        dl = cell_delta(ratio, ic, cls)
        pd = orders(dl) if min(dl) > 0.0 else None
        e2 = row["LOC2e"]
        row["tail_ok"] = pd is not None and (pd[1] >= 1.7 or dl[4] <= 0.3 * e2[4])
        row["delta"] = pd
        print("    幅の差 δ｜%s｜%s｜δ ÷ e_LOC2 %s｜尾が%s" % ("・".join("%.3e" % x for x in dl), "p₁ %.2f・p₂ %.2f" % pd if pd else "読めない", "・".join("%.2f" % (x / y) for x, y in zip(dl, e2)),
                                                    "見えない" if row["tail_ok"] else "見える"), flush=True)
        res[(ratio, ic, cls)] = row
    # --- 保つ量 ---
    print("保つ量（全ての密度比・位置・擾乱・C の最大）：")
    for form in FORMS:
        de = dd = 0.0
        for (ratio, a), r in _RUN.items():
            Sy = Sys(ratio, a)
            for C in CS:
                for ic in ("L", "S"):
                    u = r[(form, C, ic)]
                    de = max(de, abs(float(u @ (Sy.mass(1.0) * u)) - 1.0))
                    dd = max(dd, float(np.abs(Sy.B.D @ u).max()) / float(np.abs(Sy.B.D).max()) / float(np.abs(u).max()))
        print("    %-5s｜`Σ m u²` の変化（÷ 始めの値）%.1e｜拘束 `D u`（÷ 大きさ）%.1e" % (form, de, dd))
    print("運動量（u の 2 組の `1_bᵀ M u` のずれ ÷ `|v_b|` の大きい方。位置 3/7。C = 1/4・1/16・1/64）：")
    for ratio in (1e3, 1e6):
        Sy = Sys(ratio, 3.0 / 7.0)
        r = _RUN[(ratio, 3.0 / 7.0)]
        vn = np.linalg.norm(Sy.vinv(0.0), axis=0)
        n = Sy.n
        for ic in ("L", "S"):
            outs = []
            for form in FORMS:
                vals = []
                for C in (0.25, 1.0 / 16, 1.0 / 64):
                    u = r[(form, C, ic)]
                    dm = [abs(float((Sy.mass(1.0) * u)[b * n:(b + 1) * n].sum() - (Sy.mass(0.0) * r["u0"][ic])[b * n:(b + 1) * n].sum())) / float(vn[b]) for b in range(2)]
                    vals.append("%.1e" % max(dm))
                outs.append("%s %s" % (form, "・".join(vals)))
            print("    密度比 %g・擾乱 %s：%s" % (ratio, ic, "｜".join(outs)))
    # --- できあがりの語（読み方 (あ)：上から順）---
    read = [c for c in cells if res[c]["LOC1"] is not None and res[c]["LOC2"] is not None]
    ok1 = {c: (res[c]["LOC1"] is not None and min(res[c]["LOC1"]) >= 1.7) for c in cells}
    ok2 = {c: (res[c]["LOC2"] is not None and min(res[c]["LOC2"]) >= 1.7) for c in cells}
    tl = {c: res[c]["tail_ok"] for c in cells}
    nm = lambda c: "%g・%s・%s" % (c[0], c[1], "位置 0" if c[2] == "0" else "k/7")       # noqa: E731
    if len(read) < len(cells) / 2.0:
        word = "(iv) 読めない（読めた升目 %d ÷ %d）" % (len(read), len(cells))
    elif all(ok1.values()) and all(ok2.values()) and all(tl.values()):
        word = "(i) 局所でも立つ（この範囲で：2 つの幅とも、全ての升目で p₁・p₂ ≥ 1.7、尾が見えない）"
    elif sum(not v for v in ok1.values()) > len(cells) / 2.0 and sum(not v for v in ok2.values()) > len(cells) / 2.0:
        word = "(iii) 局所では立たない：通らない升目（LOC2 の p₁・p₂／MAG1 の記録）：%s。**ここで記録して止める**" % "｜".join(
            "%s %s／%.2f・%.2f" % (nm(c), ("%.2f・%.2f" % res[c]["LOC2"]) if res[c]["LOC2"] else "読めない", REC_MAG1[c][0], REC_MAG1[c][1]) for c in cells if not ok2[c])
    elif any(all(ok2[c] for c in cells if c[0] == ratio) for ratio in (1e3, 1e6)):
        word = "(ii) 立つが、帯の幅か費用が、密度比・刻みとともに増える：幅（LOC1 が通らない升目）＝ %s｜密度比（LOC2 が通らない升目）＝ %s｜刻み（尾が見える升目）＝ %s" % (
            "・".join(nm(c) for c in cells if not ok1[c]) or "無い", "・".join(nm(c) for c in cells if not ok2[c]) or "無い", "・".join(nm(c) for c in cells if not tl[c]) or "無い")
    else:
        word = "そのほか（語は付けない）：LOC1 が通らない升目 ＝ %s｜LOC2 が通らない升目 ＝ %s｜尾が見える升目 ＝ %s" % (
            "・".join(nm(c) for c in cells if not ok1[c]) or "無い", "・".join(nm(c) for c in cells if not ok2[c]) or "無い", "・".join(nm(c) for c in cells if not tl[c]) or "無い")
    print("できあがりの語（読み方 (あ)）：%s" % word)
    # --- 並べるだけ（読み方 (お)）---
    print("並べるだけ（密度比 1e3・擾乱 L・位置 0。C = 1/4・1/8・1/16・1/32。半離散の系が違う：優劣の判定にしない）：")
    for form in FORMS:
        print("    %-5s %s" % (form, "・".join("%.3e" % x for x in res[(1e3, "L", "0")][form + "e"][:4])))
    print("    記録：案 A1 の Ploc %s（177.11 節）｜形 P %s（177.1 節）" % ("・".join("%.3e" % x for x in REC_A1), "・".join("%.3e" % x for x in REC_P)))


def measure_cost():
    """測るだけ（182.4 節。読み方 (う)）：数える物と、`G` の標準でない部分の大きさ。"""
    Sy = Sys(1e3, 3.0 / 7.0)
    Cb = curl_basis(Sy.B)
    print("1 ステップの区間の数（＝ 全体の解き G の回数。C = 1/4〜1/64。位置 3/7。密度比に依らない）：%s｜位置 0 は、どの C でも 1" % "・".join(
        "%.2f" % (sum(len(Sy.pieces(k * C, (k + 1) * C)) for k in range(int(round(1.0 / C)))) * C) for C in CS))
    for w in WS:
        Wn = Win(Sy, Cb, 0.0, 0.25, w)
        print("LOC%d：局所の系の大きさ d ＝ %d（拘束の空間の次元 %d。窓 ＝ 節点の列 %d 個 × 余弦・正弦）。1 区間に、局所の指数 2 回（`exp` 1 回 ＋ 求積 %d 点：点ごとに d × d の固有の分解 1 回と積）、全体の解き 1 回" % (
            w, Wn.d, Wn.nz, len(Wn.win), SQ.size))
    print("MAG2（全体の形）：指数の大きさ %d（拘束の空間の全て）。1 区間に、指数 1 回（求積 %d 点：点ごとに %d × %d の固有の分解）。全体の解きの形では書けていない" % (Sy.nz, SQ.size, Sy.nz, Sy.nz))
    print("`G` の標準でない部分：補空間の質量の平方根の変化 `‖Σ(t_b)^{1/2} Σ(t_a)^{-1/2} − I‖₂`（位置 0・[0, 1]：窓が動かない 1 セル）と、`‖Σ(t_b) − Σ(t_a)‖₂ ÷ ‖Σ(t_a)‖₂`：")
    for ratio in (1e3, 1e6):
        S0 = Sys(ratio, 0.0)
        C0b = curl_basis(S0.B)
        outs = []
        for w in WS + (3,):
            Wn = Win(S0, C0b, 0.0, 1.0, w)
            sg = []
            for t in (0.0, 1.0):
                N = np.linalg.solve(Wn.MII(t), Wn.MIE)
                sg.append(Wn.MEE - Wn.MIE.T @ N)
            la, Qa = np.linalg.eigh(sg[0])
            lb, Qb = np.linalg.eigh(sg[1])
            X = (Qb * np.sqrt(lb)[None, :]) @ Qb.T @ (Qa / np.sqrt(la)[None, :]) @ Qa.T
            outs.append("w = %d：%.2e・%.2e" % (w, float(np.linalg.norm(X - np.eye(Wn.ne), 2)), float(np.linalg.norm(sg[1] - sg[0], 2) / np.linalg.norm(sg[0], 2))))
        print("    密度比 %g：%s（w = 3 は、大きさの減り方を見るための足し：形は流していない）" % (ratio, "｜".join(outs)))


if __name__ == "__main__":
    entry12(tools, main, {"tab": measure_tab, "cost": measure_cost}, PRED, TOOLS, __file__)
