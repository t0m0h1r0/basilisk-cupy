"""#482（F の知らせ：2 次元の最小の模型の 3 行の見込みを、流す前に固定する）の、最小の組。#518 の 68 節。門つき（`_template.entry7`）。
方式：2 次の差分（セルの中心の値 φ、面の流束）。**CCD ではない**（内部の作用素は 2 点の差。切られたセルの流束の式だけを比べる模型）。

模型：周期の単位の正方形、N × N のセル。界面は直線 `p x + q y = ξ₀, ξ₁`（mod 1。(p, q) は整数。重い相 ρ = 1 は ξ₀ ≤ z < ξ₁、軽い相 ρ = 1/r。β = 1/ρ）。
      `∇·(β∇u) = f` を、右辺 = 正しい流束 `β∇u` の面の平均の離散の発散、として解く（流束の式の誤りだけが出る形）。
      製造解：`u = V(z) cos(2πw)`、z = p x + q y、w = −q x + p y、`V′ = ρ (cos 2πz + q₀)`（V・βV′ が連続。#513 の 10 節の場と同じ形）。
形（面の差 g = Gφ → 面の流束 𝔽 = 𝔹 g。式は #513 の枝の文書 `design/482_19_error_propagation.md` の 12.1 節。ここは、その式からの書き起こし）
  area  ：行 A。面ごとに係数 1 つ：`1/ρ̄`、ρ̄ は面の双対のセルの面積の平均（#513 の 10 節の基準）。対角の質量 m = ρ̄。
  seg   ：行 A′。面ごとに係数 1 つ：`1/ρ̄`、ρ̄ は差を取る線分の上の平均（#518 の 64.3 節の (b)：2 点・抵抗の形）。
  exact ：行 B。跳びの条件を課す形（形 E。角ごとに `F_n`・`T` を解く。非対称）。質量は対角の m。
  var   ：行 C・D。変分の形（形 V。角ごとのエネルギーの形。対称）。行 C：質量は対角の m。行 D：質量は 𝔹⁻¹（射影の内積）。
読み（2 通り。68 節）
  (I)  楕円型・拡散の読み：解 = φ（セルの中心の値）、流束 = 𝔹Gφ（勾配・応力に当たる）。作用素 K = Gᵀ𝔹G の対称。
  (II) 射影の読み：状態 = 面の流束 U、射影 Π = I − 𝔹G K⁻¹Gᵀ、質量 M。‖Π‖²_M、圧力の力による M ΔU の総量、一様な流れ U₀ の運動量 M U₀。
       **Q = (Σ(M U₀)_x − Σ m_x) ÷ Σ m_x**（U₀ = (1, 0)。「保存はするが、保存する量が一様な流れの運動量と違う」大きさ）。
格子と位相：界面の位置 ξ₀ = (4 + a)/16、ξ₁ = (12 + a₂)/16、(a, a₂) = (0.2, 0.6)・(0.4, 0.8)・(0.8, 0.4)。格子 N = 96・176・256・336
      （N = 16 q′、q′ − 1 が 5 の倍数：位置も、セルの中の位相も、全ての格子で同じ）。雛形の `phases_match` で確かめる（T5）。
領域：際 = 界面からの距離 ≤ 2h（セル）／切られていない面で距離 ≤ 4h（面）。近傍 = 距離 ≤ 1/16。内部 = 距離 ≥ 1/16。距離は物理の長さ。

道具の行（`--tools`）
  (T1) 比 1：4 つの形の 𝔹 が単位行列（1e-12）。area の内部の流束の傾き（96 → 176）が 2 ± 0.3。
  (T2) 界面を格子にそろえる（(p, q) = (1, 0)、比 10）：exact と var の 𝔹 が同じ（1e-12）で、対角。内部の流束と解の傾き（96 → 176）≥ 1.7。
  (T3) 区分的に 1 次の解（`F_n`・`T` が定数）：exact の面の流束が、辺の平均に丸めで一致（1e-9）。#513 の T16 の再現。
  (T4) #513 の値の再現（N = 64、ξ = 0.25 + 0.3h・0.75 + 0.3h：#513 の枝の `482_29_variational_issues.py` の記録の「平面 θ=0.3」）：比 1e3 の Q = −0.0645 ± 0.0005、比 10 の var × 対角の ‖Π‖²_m = 1.163 ± 0.005。
  (T5) 比べの成立：格子 96・176・256・336 で切片の集合が同じ。位置を固定した 64・128 では違う（物差しが見分ける）。
  (S1 感度) Q：比 1 で |Q| ≤ 1e-12、比 10 で |Q| ≥ 1e-4。
  (S2 感度) 次数：離散の幾何を、正しい場の界面から 0.5h ずらすと、exact の内部の流束の誤差が 3 倍以上になる（N = 176、比 10）。
  (S3 感度) 構造の物差し：𝔹 の 1 要素を 1.001 倍にすると、非対称の物差しが 1e-6 以上。𝔹 の 1 行を 1.01 倍にすると、保存の物差しが 1e-8 以上。
  (F1 床) N = 336・比 1e3・exact：解の誤差（全）÷ 右辺に丸めの大きさの乱れ（相対 1e-14）を入れた時の解の変化 ≥ 10。
  (M0) 最小の組の値（位相 (0.2, 0.6)、比 10、N = 96・176）：印字だけ。

見込み（PRED。**道具の行より前に固定**。式と、#513 の節の値〔D の節・未監修〕から。68 節に写す）
  W1〜W6：下の PRED。

実行の記録
  見込み W1〜W6 を固定した版 1d629fa。道具の行は 3 回：
   1 回目（78214e0）：T4 外れ（‖Π‖²_m = 1.0911。#513 の値は「平面 θ=0.3」の物で、D は θ = 0 で比べた：元の条件を写していなかった）、
     S3 外れ（値 0 の要素を 1.001 倍にしていた）。0 回目（1d629fa）は T3 の配列の形の誤りで止まった。見込み・線は、どの回も変えていない。
   3 回目（f9cbce6。`--tools`、約 40 秒）：全て当たり。
    (T1) 比 1：𝔹 − I の最大 2.2e-16、area の内部の流束の傾き 2.00
    (T2) 界面を格子にそろえる：exact と var の 𝔹 の違い 1.3e-14、対角でない塊 0、内部の流束の傾き 1.95、解（全）の傾き 1.96
    (T3) 区分的に 1 次の解（609 面）：exact 9.5e-15｜var 2.41e-01｜area 4.70e-01
    (T4) 比 1e3 の Q = −0.0645、比 10 の var × 対角の ‖Π‖²_m = 1.1631
    (T5) 格子 96・176・256・336 で同じ True、64・128 で同じ False
    (S1) Q：比 1 で −2.0e-16、比 10 で −1.261e-02  (S2) 7.93e-04 → 2.28e-02（28.7 倍）  (S3) 8.5e-05・1.7e-05  (F1) 2.63e-03 ÷ 1.3e-15
  読む行（8f10e13。`--read`、6 並列で約 3 分）：見込み 6 本、外れ 5 本（W2〜W6）。`--ack … 5` を付けた。**測るだけの行（extra）は流していない**（止める決まり）。
    W1 当たり：Q N = −1.211・−1.211・−1.269（比 10）、−3.448・−3.448・−4.534（比 1e3）。4 格子で 4 桁まで一定、傾き 1.000。
    W2 外れ：行 D の 1 組（比 10・位相 (0.8, 0.4)）が 1.73・1.68（線 1.7）。ほかは線の中（A 0.97〜1.04、B 1.92〜1.99、D 1.89〜2.18）。
    W3 外れ：行 D の比 1e3（1.60・1.91、1.15・1.32、−0.28・−0.24）。A −0.03〜0.00、B 0.93〜0.99、D の比 10 −0.03〜0.00 は線の中。
    W4 外れ：行 D の解 1.05〜1.22（比 10）、0.93〜1.85（比 1e3）。最大は切られたセル。A 1.02〜1.25、B 1.91〜1.99 は線の中。
    W5 外れ：行 B 1.10〜1.71（線 [0.7, 1.4] より上に 4 か所）、行 D は重い側 −0.05〜0.21・軽い側 −0.04〜1.12。
    W6 外れ：行 B の保存の欠け 2.5e-14（線 ≥ 1e-6）。**物差しの欠け**：製造解が沿う向きに cos で、界面に沿う並進で変わらない汎関数は 0 になる。
       行 C（変分 × 対角）も 2.1e-15 と出た（#513 の 1.1e-2 は別の場）。B・C の保存は「読めない」。非対称（0.175・0.492）と増幅（1.272・38.05）は線のとおり。
    値の表は #518 の 68.3・68.4 節。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _template import entry7, phases_match  # noqa: E402

GRIDS = (96, 176, 256, 336)
PHASES = ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4))
RATIOS = (10.0, 1e3)
FORMS = ("area", "exact", "var")
NAMES = {"area": "A 面ごとに係数 1 つ（面積の平均）", "seg": "A′ 面ごとに係数 1 つ（線分の平均）", "exact": "B 跳びの条件を課す形", "var": "D 変分の形"}
KAPPA = 1.0
GXQ, GWQ = np.polynomial.legendre.leggauss(6)
GXQ, GWQ = 0.5 * (GXQ + 1.0), 0.5 * GWQ

TOOLS = {
    "T1": {"長さ": "N = 32（行列の一致）、96・176（傾き。波長 1/|n| = 0.45 に 43 セル以上）"},
    "T2": {"長さ": "N = 96・176（同じ位相。重い相の幅 0.5 に 48 セル以上）"},
    "T3": {"長さ": "N = 48（区分的に 1 次の解は格子に依らず厳密。界面の線の近く・周期の継ぎ目の外の面だけ）"},
    "T4": {"長さ": "N = 64（#513 の 13.2・13.3 節の値と同じ格子・同じ界面の位置）"},
    "T5": {"長さ": "読む行の格子 4 つと、対照の 64・128"},
    "S1 感度": {"長さ": "N = 96（Q は h に比例：1e-2 の大きさ）"},
    "S2 感度": {"長さ": "N = 176、比 10（内部の流束の誤差 1e-4 の大きさ、ずれ 0.5h の効きは h の 1 次）"},
    "S3 感度": {"長さ": "N = 32（行列の物差し）"},
    "F1 床": {"長さ": "N = 336、比 1e3（最も厳しい組）"},
    "M0": {"長さ": "N = 96・176（印字だけ）"},
}

_COMMON = {
    "時刻": "該当しない：静的な問題（時間の段が無い）",
    "最小": "該当しない：数え上げの見込みではない（次数・大きさの見込み。この台本そのものが最小の組）",
}
PRED = {
    "W1 一様な流れの運動量：行 D（質量 𝔹⁻¹）は、h の 1 次で小さい": dict(_COMMON, **{
        "線": "(p, q) = (1, 2)、比 10・1e3、位相 3 つ、格子 4 つ、U₀ = (1, 0)：全ての組で Q < 0。|Q| の全体の傾き（96 → 336）が [0.9, 1.1]。"
              "隣り合う格子の |Q| N の比が [0.9, 1.1]。比 1e3 で Q N が [−8.3, −2.1]",
        "見積もり": "切られた角ごとの欠け `O(1)`（沿う成分 `1/β̄ − ρ̄`）× 切られた角の割合 ∝ h（C の導き直し：#518 の 7451246547）。"
                  "大きさ：#513 の 13.3 節の −6.45・−3.23・−1.61 %（N = 64・128・256、比 1e3）＝ Q N ≈ −4.1 の 2 倍・1/2 の幅",
        "感度": "S1 感度",
        "退化": "比 1 では Q = 0（S1）。行 A・B は質量が対角の m なので、定義から Q = 0（見込みではない）",
        "床": "該当しない：Q は 1e-3〜1e-1 の大きさ、丸めは 1e-13",
    }),
    "W2 内部の流束の次数：行 A は 1、行 B・D は 2": dict(_COMMON, **{
        "線": "比 10・1e3、位相 3 つ。内部（距離 ≥ 1/16）の面の流束の誤差の最大。傾き（96 → 336）と（176 → 336）の両方が、行 A：[0.7, 1.3]、行 B・D：≥ 1.7",
        "見積もり": "#513 の 12.0 節（N = 64〜256、位相を θh でずらした列）：面ごとに係数 1 つ 0.98〜1.02、形 E 1.88〜1.97、形 V 1.88〜2.06（比 1e3）。"
                  "形 V の 2 次は C の独立の実装でも再現（#513 の 7353846115）。行 A の 1 次は C の順 102 の確かめ（全体の傾き 1.1）",
        "感度": "S2 感度",
        "退化": "誤差が床（F1）の 10 倍より小さい組は「読めない」",
        "床": 100,
    }),
    "W3 切られた辺の流束（辺の平均に対して）：行 A は 0 次、行 B は 1 次、行 D は 0 次": dict(_COMMON, **{
        "線": "比 10・1e3、位相 3 つ。辺が界面に切られた面の、|𝔽 − 正しい辺の平均| の最大 ÷ 正しい値の最大。傾き（96 → 336）と（176 → 336）の両方が、"
              "行 A：[−0.3, 0.3]、行 B：[0.7, 1.3]、行 D：[−0.3, 0.3]",
        "見積もり": "行 A：補題 102-2（面ごとに係数 1 つは、沿う成分で `O(1)` 誤り）。行 B：区分的に 1 次の解に厳密（T3）なので、滑らかな解では h の 1 次。"
                  "行 D：#513 の 12.1 節「面ごとの流束は、辺の上の平均とは点ごとには合わない（差は O(1)）」",
        "感度": "S2 感度",
        "退化": "切られた辺が無い格子は無い（斜め）",
        "床": "該当しない：読む量は 1e-3 以上（相対）",
    }),
    "W4 解（セルの中心の値）の次数：行 A は 1、行 B・D は 2（際・近傍・全）": dict(_COMMON, **{
        "線": "比 10・1e3、位相 3 つ。3 つの領域の最大ノルム。傾き（96 → 336）と（176 → 336）の両方が、行 A：[0.65, 1.35]、行 B・D：[1.65, 2.35]",
        "見積もり": "行 A：流束の欠け `O(1)` × 帯の幅 h が、そのまま解に h の 1 次（64.1 節）。行 B：流束の欠け h の 1 次 × 帯の幅 h で 2 次。"
                  "行 D：変分の形（エネルギーの誤差 1 次 → 解 2 次）。**行 D の際は、確からしさ中の下**（点ごとの流束が合わない形なので）",
        "感度": "S2 感度",
        "退化": "誤差が床（F1）の 10 倍より小さい組は「読めない」",
        "床": 100,
    }),
    "W5 際の、切られていない面の流束（各側の勾配・応力の流束型）：行 B・D は 1 次": dict(_COMMON, **{
        "線": "比 10・1e3、位相 3 つ。切られた角に接しない面で、距離 ≤ 4h。各側（重い相・軽い相）で、誤差の最大 ÷ その側の正しい流束の最大。"
              "傾き（96 → 336）が、行 B・D の両側で [0.7, 1.4]。行 A は見込みを置かない（測るだけ）",
        "見積もり": "解の誤差は 2 次だが、界面の際では格子の尺度で変わる（切られた面の流束の欠けが、面ごとに違う）：差を取ると 1 次落ちる。"
                  "外の例：VNM の界面の勾配 0.96（ノート 158 の 5.2 節）。**式の証明は無い：読み**",
        "感度": "S2 感度",
        "退化": "誤差が床（F1）の 10 倍より小さい組は「読めない」",
        "床": 100,
    }),
    "W6 構造：行 A・D は対称・保存・増幅なし。行 B は非対称で、対角の質量では保存と増幅なしが破れる": dict(_COMMON, **{
        "線": "N = 96、位相 (0.2, 0.6)、比 10・1e3。行 A：𝔹 の非対称 = 0、‖Π‖²_m ≤ 1 + 1e-8、|Σ m ΔU| ÷ Σ|m ΔU| ≤ 1e-10。"
              "行 D（質量 𝔹⁻¹）：𝔹 の非対称 ≤ 1e-12、乱数 20 本で (ΠU)ᵀ𝔹⁻¹(ΠU) ≤ Uᵀ𝔹⁻¹U（1e-10）、|Σ 𝔹⁻¹ΔU| ÷ Σ|𝔹⁻¹ΔU| ≤ 1e-10、K の固有値は半正定値（N = 32 の密行列）。"
              "行 B：𝔹 の非対称 ≥ 1e-3、‖Π‖²_m ≥ 1 + 1e-3、保存の欠け（x か y）≥ 1e-6",
        "見積もり": "行 A：𝔹 = m⁻¹ で Π は m の直交射影。行 D：Π は 𝔹⁻¹ の直交射影（#513 の 13.2 節）、ΔP = −Gφ の和は 0。"
                  "行 B：角の係数が対称でない（`β̄_x ρ̄_x ≠ β̄_y ρ̄_y`：#513 の 12.1 節）。斜交の射影は、どの対角のノルムでも 1 以上で、等号は直交の時だけ",
        "感度": "S3 感度",
        "退化": "行 B の保存の欠けが x・y の両方で 1e-6 未満なら「外れ」（保存する事になる）",
        "床": "該当しない：行列の恒等式（丸め 1e-13）と、1e-6 以上の量",
    }),
}


# ----------------------------------------------------------- 幾何 -----------------------------------------------------------
class Geo:
    """界面 p x + q y = xi[0], xi[1]（mod 1）。重い相（ρ = 1）は xi[0] ≤ frac(z) < xi[1]。"""

    def __init__(self, p, q, xi, ratio):
        self.p, self.q, self.xi, self.r = int(p), int(q), (float(xi[0]), float(xi[1])), float(ratio)
        self.nrm = math.hypot(p, q)
        self.w = self.xi[1] - self.xi[0]

    def heavy(self, z):
        f = z - np.floor(z)
        return (f >= self.xi[0]) & (f < self.xi[1])

    def hcum(self, t):
        k = np.floor(t)
        return k * self.w + np.clip(t - k - self.xi[0], 0.0, self.w)

    def hcum2(self, t):
        k = np.floor(t)
        f = t - k
        g = 0.5 * np.clip(f - self.xi[0], 0.0, self.w) ** 2 + self.w * np.maximum(f - self.xi[1], 0.0)
        g1 = 0.5 * self.w ** 2 + self.w * (1.0 - self.xi[1])
        return self.w * k * (k - 1.0) / 2.0 + k * g1 + k * self.w * f + g

    def seg(self, x0, y0, axis, length):
        """(x0, y0) から軸の向きに長さ length の線分の上の、重い相の割合。"""
        z0 = self.p * x0 + self.q * y0
        L = (self.p if axis == 0 else self.q) * length
        if L == 0:
            return self.heavy(z0).astype(float)
        return np.clip((self.hcum(z0 + L) - self.hcum(z0)) / L, 0.0, 1.0)

    def area(self, x0, y0, wx, wy):
        """左下 (x0, y0)、大きさ wx × wy の長方形の中の、重い相の割合。"""
        z0 = self.p * x0 + self.q * y0
        a, b = self.p * wx, self.q * wy
        if a == 0 and b == 0:
            return self.heavy(z0).astype(float)
        if b == 0:
            return np.clip((self.hcum(z0 + a) - self.hcum(z0)) / a, 0.0, 1.0)
        if a == 0:
            return np.clip((self.hcum(z0 + b) - self.hcum(z0)) / b, 0.0, 1.0)
        v = (self.hcum2(z0 + a + b) - self.hcum2(z0 + a) - self.hcum2(z0 + b) + self.hcum2(z0)) / (a * b)
        return np.clip(v, 0.0, 1.0)

    def dist(self, x, y):
        z = self.p * x + self.q * y
        d = [np.abs(np.mod(z - c + 0.5, 1.0) - 0.5) for c in self.xi]
        return np.minimum(d[0], d[1]) / self.nrm

    def rho(self, f):
        return f + (1.0 - f) / self.r

    def beta(self, f):
        return f + (1.0 - f) * self.r

    # ---- 正しい場 ----
    def q0(self):
        s = lambda t: math.sin(2 * math.pi * t) / (2 * math.pi)          # noqa: E731
        ih = s(self.xi[1]) - s(self.xi[0])
        return -(ih - ih / self.r) / (self.w + (1.0 - self.w) / self.r)

    def V(self, z):
        q0 = self.q0()
        S = lambda t: np.sin(2 * np.pi * t) / (2 * np.pi) + q0 * t       # noqa: E731
        f = z - np.floor(z)
        a, b = self.xi
        return (S(np.minimum(f, a)) - S(0.0)) / self.r + (S(np.clip(f, a, b)) - S(a)) + (S(np.maximum(f, b)) - S(b)) / self.r

    def u(self, x, y):
        return self.V(self.p * x + self.q * y) * np.cos(2 * np.pi * KAPPA * (-self.q * x + self.p * y))

    def flux(self, x, y):
        z = self.p * x + self.q * y
        w = -self.q * x + self.p * y
        c = np.cos(2 * np.pi * z) + self.q0()
        g = np.cos(2 * np.pi * KAPPA * w)
        gp = -2 * np.pi * KAPPA * np.sin(2 * np.pi * KAPPA * w)
        bv = np.where(self.heavy(z), 1.0, self.r) * self.V(z) * gp
        return self.p * c * g - self.q * bv, self.q * c * g + self.p * bv

    def edge_avg(self, comp, x0, y0, dx, dy):
        """(x0, y0) から (dx, dy) の辺の上の、流束の成分 comp の平均（界面で区切って Gauss）。"""
        z0 = self.p * x0 + self.q * y0
        dz = self.p * dx + self.q * dy
        if dz == 0:
            cuts = [np.zeros_like(z0), np.ones_like(z0), np.ones_like(z0), np.ones_like(z0)]
        else:
            t1 = np.clip(np.mod(self.xi[0] - z0, 1.0) / dz, 0.0, 1.0)
            t2 = np.clip(np.mod(self.xi[1] - z0, 1.0) / dz, 0.0, 1.0)
            cuts = [np.zeros_like(z0), np.minimum(t1, t2), np.maximum(t1, t2), np.ones_like(z0)]
        out = np.zeros_like(z0)
        for a, b in zip(cuts[:-1], cuts[1:]):
            for gx, gw in zip(GXQ, GWQ):
                t = a + (b - a) * gx
                out += (b - a) * gw * self.flux(x0 + t * dx, y0 + t * dy)[comp]
        return out


def offsets(ph):
    return ((4.0 + ph[0]) / 16.0, (12.0 + ph[1]) / 16.0)


def mesh(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return h, X, Y


def shift(n, di, dj):
    idx = np.arange(n * n).reshape(n, n)
    return sp.csr_matrix((np.ones(n * n), (idx.ravel(), np.roll(np.roll(idx, -di, 0), -dj, 1).ravel())), shape=(n * n, n * n))


def grads(n):
    h = 1.0 / n
    eye = sp.identity(n * n, format="csr")
    Gx = (eye - shift(n, -1, 0)) / h
    Gy = (eye - shift(n, 0, -1)) / h
    return sp.vstack([Gx, Gy]).tocsr()


def corner_data(n, geo):
    h, X, Y = mesh(n)
    out = {}
    for sx in (0, 1):
        for sy in (0, 1):
            xf, yf = X + sx * h, Y + sy * h
            out[sx, sy] = (geo.area(X + 0.5 * sx * h, Y + 0.5 * sy * h, 0.5 * h, 0.5 * h),      # 四半分のセル
                           geo.seg(xf - 0.5 * h, Y + 0.5 * h, 0, h),                            # x の差の線分
                           geo.seg(X + 0.5 * h, yf - 0.5 * h, 1, h),                            # y の差の線分
                           geo.seg(xf, Y + 0.5 * sy * h, 1, 0.5 * h),                           # x の面の辺の、角の側の半分
                           geo.seg(X + 0.5 * sx * h, yf, 0, 0.5 * h))                           # y の面の辺の、角の側の半分
    return out


def dual_fraction(n, geo):
    h, X, Y = mesh(n)
    return geo.area(X - 0.5 * h, Y, h, h), geo.area(X, Y - 0.5 * h, h, h)


def build_B(n, geo, form):
    """面の差 → 面の流束の行列 𝔹（2N² × 2N²）。"""
    h, X, Y = mesh(n)
    N2 = n * n
    if form in ("area", "seg"):
        if form == "area":
            fu, fv = dual_fraction(n, geo)
        else:
            fu, fv = geo.seg(X - 0.5 * h, Y + 0.5 * h, 0, h), geo.seg(X + 0.5 * h, Y - 0.5 * h, 1, h)
        return sp.diags(np.concatenate([1.0 / geo.rho(fu).ravel(), 1.0 / geo.rho(fv).ravel()])).tocsr()
    nx, ny = geo.p / geo.nrm, geo.q / geo.nrm
    cd = corner_data(n, geo)
    P = [[sp.csr_matrix((N2, N2)) for _ in range(2)] for _ in range(2)]
    for (sx, sy), (fa, fx, fy, ex, ey) in cd.items():
        ra, ba = geo.rho(fa), geo.beta(fa)
        rx, ry = geo.rho(fx), geo.rho(fy)
        det = nx * nx * rx + ny * ny * ry
        r11, r12, r21, r22 = nx / det, ny / det, -ny * ry / det, nx * rx / det           # (F_n, T) = Rinv (g_x, g_y)
        if form == "exact":
            bx, by = geo.beta(ex), geo.beta(ey)
            M = (nx * r11 - bx * ny * r21, nx * r12 - bx * ny * r22, ny * r11 + by * nx * r21, ny * r12 + by * nx * r22)
        elif form == "var":
            M = (ra * r11 * r11 + ba * r21 * r21, ra * r11 * r12 + ba * r21 * r22, ra * r11 * r12 + ba * r21 * r22, ra * r12 * r12 + ba * r22 * r22)
        else:
            raise ValueError(form)
        Eu, Ev = shift(n, sx, 0), shift(n, 0, sy)
        d = [sp.diags(a.ravel()) for a in M]
        P[0][0] = P[0][0] + 0.25 * Eu.T @ d[0] @ Eu
        P[0][1] = P[0][1] + 0.25 * Eu.T @ d[1] @ Ev
        P[1][0] = P[1][0] + 0.25 * Ev.T @ d[2] @ Eu
        P[1][1] = P[1][1] + 0.25 * Ev.T @ d[3] @ Ev
    return sp.bmat(P).tocsr()


def masks(n, geo):
    """面ごと：辺が切られているか、切られた角に接するか、中心の距離、中心の相。セルごと：距離。"""
    h, X, Y = mesh(n)
    cut = lambda f: (f > 1e-9) & (f < 1.0 - 1e-9)                         # noqa: E731
    cd = corner_data(n, geo)
    tx = np.zeros((n, n), bool)
    ty = np.zeros((n, n), bool)
    for (sx, sy), parts in cd.items():
        c = np.zeros((n, n), bool)
        for f in parts:
            c |= cut(f)
        tx |= np.roll(c, sx, axis=0)
        ty |= np.roll(c, sy, axis=1)
    ex, ey = cut(geo.seg(X, Y, 1, h)), cut(geo.seg(X, Y, 0, h))
    dx, dy = geo.dist(X, Y + 0.5 * h), geo.dist(X + 0.5 * h, Y)
    hx, hy = geo.heavy(geo.p * X + geo.q * (Y + 0.5 * h)), geo.heavy(geo.p * (X + 0.5 * h) + geo.q * Y)
    cat = lambda a, b: np.concatenate([a.ravel(), b.ravel()])              # noqa: E731
    return dict(edge=cat(ex, ey), touch=cat(tx, ty), dist=cat(dx, dy), heavy=cat(hx, hy), cell=geo.dist(X + 0.5 * h, Y + 0.5 * h).ravel(),
                cellcut=cut(geo.area(X, Y, h, h)).ravel())


def exact_fields(n, ex):
    h, X, Y = mesh(n)
    Fu = ex.edge_avg(0, X, Y, 0.0, h)
    Fv = ex.edge_avg(1, X, Y, h, 0.0)
    return np.concatenate([Fu.ravel(), Fv.ravel()]), ex.u(X + 0.5 * h, Y + 0.5 * h).ravel()


def solve(n, geo, form, ex=None, want=False):
    """離散の問題を解いて、誤差の読みを返す。ex：正しい場の幾何（省くと geo）。"""
    ex = geo if ex is None else ex
    h = 1.0 / n
    G = grads(n)
    B = build_B(n, geo, form)
    F, uc = exact_fields(n, ex)
    Gr = G[:, 1:].tocsr()
    K = (Gr.T @ B @ Gr).tocsc()
    lu = spl.splu(K)
    rhs = Gr.T @ F
    phi = np.concatenate([[0.0], lu.solve(rhs)])
    Fh = B @ (G @ phi)
    mk = masks(n, geo)
    ep = phi - uc
    ep = ep - ep.mean()
    us = np.abs(uc - uc.mean()).max()
    ef = np.abs(F - Fh)
    aF = np.abs(F)
    out = {"h": h}
    for nm, sel in (("際", mk["cell"] <= 2.0 * h), ("近傍", mk["cell"] <= 1.0 / 16.0), ("全", np.ones(n * n, bool))):
        out["解 " + nm] = float(np.abs(ep[sel]).max() / us)
        out["解2 " + nm] = float(np.sqrt(np.mean(ep[sel] ** 2)) / us)
    out["解 切"] = float(np.abs(ep[mk["cellcut"]]).max() / us)                      # 記録だけ：切られたセルと、切られていない際のセルを分ける
    out["解 純際"] = float(np.abs(ep[~mk["cellcut"] & (mk["cell"] <= 4.0 * h)]).max() / us)
    inner = mk["dist"] >= 1.0 / 16.0
    out["内部"] = float(ef[inner].max())
    out["辺"] = float(ef[mk["edge"]].max() / aF[mk["edge"]].max())
    pure = ~mk["touch"]
    for nm, side in (("重", mk["heavy"]), ("軽", ~mk["heavy"])):
        sc = aF[pure & side].max()
        out["内部 " + nm] = float(ef[inner & side & pure].max() / sc)
        out["際面 " + nm] = float(ef[pure & side & (mk["dist"] <= 4.0 * h)].max() / sc)
    if want:
        out.update(dict(G=G, Gr=Gr, B=B, K=K, lu=lu, F=F, phi=phi, uc=uc, rhs=rhs, us=us, ep=ep))
    return out


def slope(e1, e2, n1, n2):
    if not (e1 > 0 and e2 > 0):
        return float("nan")
    return math.log(e1 / e2) / math.log(n2 / n1)


# ----------------------------------------------------------- 射影の読み -----------------------------------------------------------
def mass_diag(n, geo):
    fu, fv = dual_fraction(n, geo)
    return np.concatenate([geo.rho(fu).ravel(), geo.rho(fv).ravel()])


def asym(A):
    A = sp.csr_matrix(A)
    return float(abs(A - A.T).max() / abs(A).max())


def projector(G, B):
    Gr = G[:, 1:].tocsr()
    lu = spl.splu((Gr.T @ B @ Gr).tocsc())
    Bt = B.T.tocsr()

    def proj(U):
        return U - B @ (Gr @ lu.solve(Gr.T @ U))

    def proj_t(V):
        return V - Gr @ lu.solve(Gr.T @ (Bt @ V), trans="T")
    return proj, proj_t


def proj_norm_diag(n, G, B, m):
    """‖Π‖²_m（対角の質量 m）。"""
    proj, proj_t = projector(G, B)
    sm = np.sqrt(m)
    A = spl.LinearOperator((m.size, m.size), matvec=lambda x: proj_t(m * proj(x / sm)) / sm, dtype=float)
    val = spl.eigsh(A, k=1, which="LA", tol=1e-7, maxiter=5000, return_eigenvectors=False)
    return float(val[0])


def conservation(n, G, B, F, mass):
    """圧力の力による M ΔU の総量 ÷ 絶対値の総量（x・y）。mass(ΔU) = M ΔU。"""
    proj = projector(G, B)[0]
    md = mass(proj(F) - F)
    N2 = n * n
    return float(abs(md[:N2].sum()) / np.abs(md[:N2]).sum()), float(abs(md[N2:].sum()) / np.abs(md[N2:]).sum())


def uniform_momentum(n, geo, B, m, U0=(1.0, 0.0)):
    """行 D の質量 𝔹⁻¹ での、一様な流れの運動量。戻り値：Q、沿わない向きの誘われる量、帯の面での最大の違い（相対）。"""
    N2 = n * n
    U = np.concatenate([np.full(N2, U0[0]), np.full(N2, U0[1])])
    P = spl.splu(sp.csc_matrix(B)).solve(U)
    Pm = m * U
    tot = Pm.sum()
    par = (P * U).sum() - tot                                             # U₀ の向きの運動量の総量の差（= エネルギーの差の 2 倍）
    perp = (P[:N2] * (-U0[1]) + P[N2:] * U0[0]).sum()
    near = np.abs(P - Pm).max() / m.max() if True else 0.0
    return float(par / tot), float(perp / tot), float(near)


def lumped_estimate(n, geo):
    """角ごとの式（組み立てない）での Q の見積もり：Σ ¼ [U₀ᵀC⁻¹U₀ − ρ̄_a] ÷ Σ m_x、U₀ = (1, 0)、C⁻¹ = R diag(1/ρ̄_a, 1/β̄_a) Rᵀ。"""
    nx, ny = geo.p / geo.nrm, geo.q / geo.nrm
    s = 0.0
    for (sx, sy), (fa, fx, fy, ex, ey) in corner_data(n, geo).items():
        ra, ba, rx = geo.rho(fa), geo.beta(fa), geo.rho(fx)
        s += 0.25 * ((nx * rx) ** 2 / ra + ny * ny / ba - ra).sum()
    return float(s / geo.rho(dual_fraction(n, geo)[0]).sum())


def structure(n, geo, form, mass_kind):
    """射影の読みの構造の量。mass_kind：'diag'（m）か 'Binv'（𝔹⁻¹）。"""
    G = grads(n)
    B = build_B(n, geo, form)
    F = exact_fields(n, geo)[0]
    m = mass_diag(n, geo)
    out = {"非対称": asym(B)}
    if mass_kind == "diag":
        out["増幅"] = proj_norm_diag(n, G, B, m)
        out["保存"] = conservation(n, G, B, F, lambda d: m * d)
    else:
        luB = spl.splu(sp.csc_matrix(B))
        proj = projector(G, B)[0]
        rng = np.random.default_rng(7)
        worst = 0.0
        for _ in range(20):
            U = rng.standard_normal(2 * n * n)
            PU = proj(U)
            worst = max(worst, float((PU @ luB.solve(PU)) / (U @ luB.solve(U))))
        out["増幅"] = worst
        out["保存"] = conservation(n, G, B, F, luB.solve)
    return out


def dense_K(n, geo, form):
    """(I) の読み：K = Gᵀ𝔹G の非対称、−K の固有値の実部の最大 ÷ 大きさ、台形 1 段（τ = h）の 2 ノルム。"""
    G = grads(n)
    K = (G.T @ build_B(n, geo, form) @ G).toarray()
    ev = np.linalg.eigvals(-K)
    tau = 1.0 / n
    I = np.eye(n * n)
    R = np.linalg.solve(I + 0.5 * tau * K, I - 0.5 * tau * K)
    return float(np.abs(K - K.T).max() / np.abs(K).max()), float(ev.real.max() / np.abs(ev).max()), float(np.linalg.norm(R, 2))


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    g1 = Geo(1, 2, offsets(PHASES[0]), 1.0)
    dev = max(abs(build_B(32, g1, f) - sp.identity(2 * 32 * 32)).max() for f in ("area", "seg", "exact", "var"))
    e = [solve(N, g1, "area")["内部"] for N in (96, 176)]
    s = slope(e[0], e[1], 96, 176)
    ok["T1"] = dev <= 1e-12 and abs(s - 2.0) <= 0.3
    print("(T1) 比 1：𝔹 − I の最大 %.1e、area の内部の流束の傾き %.2f（%.2e → %.2e）  %s" % (dev, s, e[0], e[1], "当たり" if ok["T1"] else "外れ"))

    g2 = Geo(1, 0, offsets((0.4, 0.8)), 10.0)
    Be, Bv = build_B(96, g2, "exact"), build_B(96, g2, "var")
    N2 = 96 * 96
    d2 = float(abs(Be - Bv).max() / abs(Be).max())
    off = float(max(abs(Be[:N2, N2:]).max(), abs(Be[N2:, :N2]).max()))
    r2 = [solve(N, g2, "exact") for N in (96, 176)]
    sf, sp_ = slope(r2[0]["内部"], r2[1]["内部"], 96, 176), slope(r2[0]["解 全"], r2[1]["解 全"], 96, 176)
    ok["T2"] = d2 <= 1e-12 and off <= 1e-12 and sf >= 1.7 and sp_ >= 1.7
    print("(T2) 界面を格子にそろえる：exact と var の 𝔹 の違い %.1e、対角でない塊 %.1e、内部の流束の傾き %.2f、解（全）の傾き %.2f  %s"
          % (d2, off, sf, sp_, "当たり" if ok["T2"] else "外れ"))

    n = 48
    g3 = Geo(1, 2, offsets(PHASES[0]), 10.0)
    h, X, Y = mesh(n)
    zl = 1.0 + g3.xi[0]                                                    # 界面の線 z = 1 + ξ₀（領域の中ほど）
    Fn, T = 0.7, -1.3
    nx, ny = g3.p / g3.nrm, g3.q / g3.nrm
    xc, yc = X + 0.5 * h, Y + 0.5 * h
    d = (g3.p * xc + g3.q * yc - zl) / g3.nrm
    phi = (np.where(d >= 0, 1.0, 1.0 / g3.r) * Fn * d + T * (-ny * xc + nx * yc)).ravel()
    G = grads(n)
    want = np.concatenate([(nx * Fn - ny * T * g3.beta(g3.seg(X, Y, 1, h))).ravel(), (ny * Fn + nx * T * g3.beta(g3.seg(X, Y, 0, h))).ravel()])
    zf = np.concatenate([(g3.p * X + g3.q * (Y + 0.5 * h)).ravel(), (g3.p * (X + 0.5 * h) + g3.q * Y).ravel()])
    ii = np.concatenate([np.arange(n * n) // n, np.arange(n * n) // n])
    jj = np.concatenate([np.arange(n * n) % n, np.arange(n * n) % n])
    sel = (np.abs(zf - zl) <= 0.15) & (ii >= 3) & (ii <= n - 4) & (jj >= 3) & (jj <= n - 4)
    t3 = {f: float(np.abs(build_B(n, g3, f) @ (G @ phi) - want)[sel].max() / np.abs(want[sel]).max()) for f in ("exact", "var", "area")}
    ok["T3"] = t3["exact"] <= 1e-9 and int(sel.sum()) >= 50
    print("(T3) 区分的に 1 次の解：面の流束と辺の平均の違い（相対、%d 面）exact %.1e｜var %.2e｜area %.2e  %s"
          % (int(sel.sum()), t3["exact"], t3["var"], t3["area"], "当たり" if ok["T3"] else "外れ"))

    xi4 = (0.25 + 0.3 / 64, 0.75 + 0.3 / 64)                              # #513 の台本の「平面 θ=0.3」（1 回目は θ = 0 で流して、‖Π‖²_m が合わなかった：元の条件を写していなかった）
    g4 = Geo(1, 2, xi4, 1e3)
    q4 = uniform_momentum(64, g4, build_B(64, g4, "var"), mass_diag(64, g4))
    g4b = Geo(1, 2, xi4, 10.0)
    p4 = proj_norm_diag(64, grads(64), build_B(64, g4b, "var"), mass_diag(64, g4b))
    ok["T4"] = abs(q4[0] + 0.0645) <= 0.0005 and abs(p4 - 1.163) <= 0.005
    print("(T4) #513 の値の再現（N = 64）：比 1e3 の Q = %.4f（#513：−0.0645）、比 10 の var × 対角の ‖Π‖²_m = %.4f（#513：1.163）  %s"
          % (q4[0], p4, "当たり" if ok["T4"] else "外れ"))

    def off_of(ph):
        return lambda N: [z - 1.5 / N for z in offsets(ph)]                # セルの中心の z は (整数 + (p + q)/2)/N：その分だけずらして、節点の形に
    t5 = all(phases_match(GRIDS, (1, 2), off_of(ph), show=False) for ph in PHASES)
    t5_bad = phases_match((64, 128), (1, 2), off_of(PHASES[0]), show=False)
    ok["T5"] = t5 and not t5_bad
    print("(T5) 比べの成立（切片の集合）：格子 %s で同じ %s、位置を固定した 64・128 で同じ %s  %s" % ("・".join(map(str, GRIDS)), t5, t5_bad, "当たり" if ok["T5"] else "外れ"))

    qs = []
    for r in (1.0, 10.0):
        g = Geo(1, 2, offsets(PHASES[0]), r)
        qs.append(uniform_momentum(96, g, build_B(96, g, "var"), mass_diag(96, g))[0])
    ok["S1 感度"] = abs(qs[0]) <= 1e-12 and abs(qs[1]) >= 1e-4
    print("(S1 感度) Q：比 1 で %.1e、比 10 で %.3e  %s" % (qs[0], qs[1], "当たり" if ok["S1 感度"] else "外れ"))

    n = 176
    gs = Geo(1, 2, offsets(PHASES[0]), 10.0)
    gsh = Geo(1, 2, tuple(z + 0.5 / n for z in offsets(PHASES[0])), 10.0)
    e0, e1 = solve(n, gs, "exact")["内部"], solve(n, gsh, "exact", ex=gs)["内部"]
    ok["S2 感度"] = e1 >= 3.0 * e0
    print("(S2 感度) exact の内部の流束の誤差：幾何が合う %.2e、0.5h ずらす %.2e（%.1f 倍）  %s" % (e0, e1, e1 / e0, "当たり" if ok["S2 感度"] else "外れ"))

    n = 32
    g = Geo(1, 2, offsets(PHASES[0]), 10.0)
    Bv = build_B(n, g, "var").tolil()
    Bc = build_B(n, g, "var").tocoo()
    k_ = int(np.argmax(np.where(Bc.row != Bc.col, np.abs(Bc.data), 0.0)))          # 対角でない要素のうち、最も大きい物（1 回目は値 0 の要素を選んで、物差しが動かなかった）
    r0, c0 = int(Bc.row[k_]), int(Bc.col[k_])
    Bb = Bv.copy()
    Bb[r0, c0] = Bv[r0, c0] * 1.001
    a_s = asym(Bb.tocsr())
    Ba = build_B(n, g, "area").tolil()
    k0 = int(np.argmax(masks(n, g)["edge"]))
    Ba[k0, k0] = Ba[k0, k0] * 1.01
    m = mass_diag(n, g)
    c_s = max(conservation(n, grads(n), Ba.tocsr(), exact_fields(n, g)[0], lambda d: m * d))
    ok["S3 感度"] = a_s >= 1e-6 and c_s >= 1e-8
    print("(S3 感度) 1 要素を 1.001 倍：非対称の物差し %.1e。1 行を 1.01 倍：保存の物差し %.1e  %s" % (a_s, c_s, "当たり" if ok["S3 感度"] else "外れ"))

    n = 336
    g = Geo(1, 2, offsets(PHASES[0]), 1e3)
    w = solve(n, g, "exact", want=True)
    rng = np.random.default_rng(3)
    ph2 = np.concatenate([[0.0], w["lu"].solve(w["rhs"] * (1.0 + 1e-14 * rng.standard_normal(w["rhs"].size)))])
    dp = ph2 - w["phi"]
    fl = float(np.abs(dp - dp.mean()).max() / w["us"])
    ratio = w["解 全"] / max(fl, 1e-300)
    ok["F1 床"] = ratio >= 10.0
    print("(F1 床) N = 336・比 1e3・exact：解の誤差（全）%.2e、丸めの大きさの乱れによる変化 %.1e（比 %.0f）  %s" % (w["解 全"], fl, ratio, "当たり" if ok["F1 床"] else "外れ"))

    g = Geo(1, 2, offsets(PHASES[0]), 10.0)
    for f in ("area", "seg", "exact", "var"):
        r = [solve(N, g, f) for N in (96, 176)]
        print("(M0) %s：解 際 %.2e → %.2e｜解 全 %.2e → %.2e｜内部の流束 %.2e → %.2e｜切られた辺 %.2e → %.2e"
              % (NAMES[f], r[0]["解 際"], r[1]["解 際"], r[0]["解 全"], r[1]["解 全"], r[0]["内部"], r[1]["内部"], r[0]["辺"], r[1]["辺"]))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def _case(args):
    r, ph, f, pq = args
    geo_of = lambda: Geo(pq[0], pq[1], offsets(ph), r)                    # noqa: E731
    rows = []
    for N in GRIDS:
        g = geo_of()
        o = solve(N, g, f)
        if f == "var":
            o["Q"] = uniform_momentum(N, g, build_B(N, g, "var"), mass_diag(N, g))
            o["Q式"] = lumped_estimate(N, g)
        rows.append(o)
    return args, rows


def run_cases(cases):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(6, len(cases))) as pool:
        return dict(pool.map(_case, cases))


def sl(rows, key, i0):
    return slope(rows[i0][key], rows[-1][key], GRIDS[i0], GRIDS[-1])


def main():
    res = {}
    cases = [(r, ph, f, (1, 2)) for r in RATIOS for ph in PHASES for f in FORMS]
    R = run_cases(cases)
    hit = {k: True for k in ("W1", "W2", "W3", "W4", "W5")}
    print("読む行：(p, q) = (1, 2)。傾きは（96 → 336）・（176 → 336）。")
    for r in RATIOS:
        for ph in PHASES:
            rows = R[(r, ph, "var", (1, 2))]
            q = [o["Q"][0] for o in rows]
            qn = [v * N for v, N in zip(q, GRIDS)]
            s = slope(abs(q[0]), abs(q[-1]), GRIDS[0], GRIDS[-1])
            ok = all(v < 0 for v in q) and 0.9 <= s <= 1.1 and all(0.9 <= a / b <= 1.1 for a, b in zip(qn[:-1], qn[1:]))
            if r == 1e3:
                ok = ok and all(-8.3 <= v <= -2.1 for v in qn)
            hit["W1"] &= ok
            print("W1 比 %g 位相 %s：Q = %s｜Q N = %s｜傾き %.3f｜誘われる横の量 %s｜角ごとの式の見積もり Q = %s  %s"
                  % (r, ph, "・".join("%.4e" % v for v in q), "・".join("%.3f" % v for v in qn), s,
                     "・".join("%.2e" % o["Q"][1] for o in rows), "・".join("%.4e" % o["Q式"] for o in rows), "当たり" if ok else "外れ"))
    lines = {"W2": {"area": (0.7, 1.3), "exact": (1.7, 9.0), "var": (1.7, 9.0)}, "W3": {"area": (-0.3, 0.3), "exact": (0.7, 1.3), "var": (-0.3, 0.3)},
             "W4": {"area": (0.65, 1.35), "exact": (1.65, 2.35), "var": (1.65, 2.35)}, "W5": {"exact": (0.7, 1.4), "var": (0.7, 1.4)}}
    keys = {"W2": ("内部",), "W3": ("辺",), "W4": ("解 際", "解 近傍", "解 全"), "W5": ("際面 重", "際面 軽")}
    for r in RATIOS:
        for ph in PHASES:
            for f in FORMS:
                rows = R[(r, ph, f, (1, 2))]
                txt = []
                for w in ("W2", "W3", "W4", "W5"):
                    for key in keys[w]:
                        s0, s1 = sl(rows, key, 0), sl(rows, key, 1)
                        ok = True
                        if f in lines[w]:
                            lo, hi = lines[w][f]
                            ok = (lo <= s0 <= hi) and (w == "W5" or lo <= s1 <= hi)
                            hit[w] &= ok
                        txt.append("%s %s（%.2f・%.2f）%s" % (key, "・".join("%.2e" % o[key] for o in rows), s0, s1, "" if ok else "✗"))
                print("比 %g 位相 %s %s：%s" % (r, ph, NAMES[f], "｜".join(txt)))
                print("    記録：解・切られたセル %s（%.2f）｜解・切られていない際のセル %s（%.2f）｜解の L2（全）%s（%.2f）｜内部（各側、相対）重 %s 軽 %s"
                      % ("・".join("%.2e" % o["解 切"] for o in rows), sl(rows, "解 切", 0), "・".join("%.2e" % o["解 純際"] for o in rows), sl(rows, "解 純際", 0),
                         "・".join("%.2e" % o["解2 全"] for o in rows), sl(rows, "解2 全", 0), "・".join("%.2e" % o["内部 重"] for o in rows), "・".join("%.2e" % o["内部 軽"] for o in rows)))
    ok6 = True
    for r in RATIOS:
        g = Geo(1, 2, offsets(PHASES[0]), r)
        sa, sb, sc, sd = structure(96, g, "area", "diag"), structure(96, g, "exact", "diag"), structure(96, g, "var", "diag"), structure(96, g, "var", "Binv")
        g32 = Geo(1, 2, offsets(PHASES[0]), r)
        ka, kb, kd = dense_K(32, g32, "area"), dense_K(32, g32, "exact"), dense_K(32, g32, "var")
        a_ok = sa["非対称"] == 0.0 and sa["増幅"] <= 1 + 1e-8 and max(sa["保存"]) <= 1e-10
        d_ok = sd["非対称"] <= 1e-12 and sd["増幅"] <= 1 + 1e-10 and max(sd["保存"]) <= 1e-10 and kd[0] <= 1e-12 and kd[1] <= 1e-9
        b_ok = sb["非対称"] >= 1e-3 and sb["増幅"] >= 1 + 1e-3 and max(sb["保存"]) >= 1e-6
        ok6 &= a_ok and d_ok and b_ok
        for nm, s_, k_, o_ in (("A（質量 m）", sa, ka, a_ok), ("B（質量 m）", sb, kb, b_ok), ("C＝変分 × 対角（記録だけ）", sc, None, True), ("D（質量 𝔹⁻¹）", sd, kd, d_ok)):
            print("W6 比 %g %s：𝔹 の非対称 %.2e｜増幅 %.6f｜保存の欠け x %.1e・y %.1e%s  %s"
                  % (r, nm, s_["非対称"], s_["増幅"], s_["保存"][0], s_["保存"][1],
                     "" if k_ is None else "｜(I) K の非対称 %.2e、−K の固有値の実部の最大 ÷ 大きさ %.1e、台形 1 段の 2 ノルム %.6f" % k_, "当たり" if o_ else "外れ"))
    hit["W6"] = ok6
    for k in PRED:
        res[k] = bool(hit[k.split()[0]])
    return res


def main_extra():
    """測るだけ：(1, 3) の角度、行 A′（線分の平均）、U₀ の向きごとの Q。"""
    cases = [(10.0, PHASES[0], f, (1, 3)) for f in FORMS] + [(r, PHASES[0], "seg", (1, 2)) for r in RATIOS]
    R = run_cases(cases)
    for (r, ph, f, pq), rows in R.items():
        txt = ["%s %s（%.2f・%.2f）" % (key, "・".join("%.2e" % o[key] for o in rows), sl(rows, key, 0), sl(rows, key, 1))
               for key in ("内部", "辺", "解 際", "解 全", "際面 重", "際面 軽")]
        print("測るだけ：(p, q) = %s 比 %g %s：%s" % (pq, r, NAMES[f], "｜".join(txt)))
        if f == "var":
            print("    Q = %s｜Q N = %s" % ("・".join("%.4e" % o["Q"][0] for o in rows), "・".join("%.3f" % (o["Q"][0] * N) for o, N in zip(rows, GRIDS))))
    for r in RATIOS:
        g = Geo(1, 2, offsets(PHASES[0]), r)
        B, m = build_B(96, g, "var"), mass_diag(96, g)
        nx, ny = g.p / g.nrm, g.q / g.nrm
        for nm, U0 in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("法線", (nx, ny)), ("沿う向き", (-ny, nx))):
            q = uniform_momentum(96, g, B, m, U0)
            print("測るだけ：比 %g、N = 96、U₀ の向き %s：Q = %.4e、直交する向きに誘われる量 %.3e、面ごとの違いの最大 ÷ 質量の最大 %.3f" % (r, nm, q[0], q[1], q[2]))
    return {}


if __name__ == "__main__":
    entry7(tools, main, {"extra": main_extra}, PRED, TOOLS, __file__)
