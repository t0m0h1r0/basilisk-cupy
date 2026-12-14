"""#482 順 187（B の #482 7682653913 の「D」・7682665028 の「D へ」。行：G2〔R1・R1′〕・G3・G6 の (M2)）：形 P2（β = ½：順 186）を、拘束なしの環の模型（順 179）で 1 回 確かめる。
`design/482_187_p2_ring.md`。門つき（`_template.entry12`）。1 回だけ（B の打ち切り：外れたら止める）。
**方式（同一性）**：流すのは、順 179 の、いちばん小さい模型（1 次元の周期の環・密度の帯が速さ 1 で並進・運ぶ値は 2 点の平均〔歪対称〕・圧力の拘束は無い）。時間の形は、この台本の中で組む形 P2。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。提供側の値（形 P・Pπ・案 A・A1）の方式でもない。** 採用の候補の設計ではない（検証の段 (4)：最小の模型）。
形 P2（β = ½。順 186 の 186.2 節）：区間（流束が一定・質量が 1 次式）の中で、制御体積 i の式 `m u′ = ½ F_in (c_{i−1} − u) + ½ F_out (u − c_{i+1})`（自分の値は時刻ごと・隣の値は、区間の時間平均 c）。
  閉じた解：`u(t) = q + (u_a − q) √(m_a/m(t))`、`q = (F_in c_{i−1} − F_out c_{i+1}) ÷ (F_in − F_out)`。時間平均と終わりの値は、
  `c = k̄ u_a + w_c (F_in c_{i−1} − F_out c_{i+1})`、`u_b = k_e u_a + w_e (F_in c_{i−1} − F_out c_{i+1})`、
  `k̄ = 2√m_a ÷ (√m_a + √m_b)`、`k_e = √(m_a/m_b)`、`w_c = L ÷ (√m_a + √m_b)²`、`w_e = L ÷ (√m_b (√m_a + √m_b))`（L ＝ 区間の長さ。質量が変わらない制御体積でも、同じ式）。c の連立（3 重対角・周期）を解く。
  P2   ：事象で分けた区間ごとに、形 P2 を 1 回（小区間なし）。
  P2A1 ：区間を、質量の割合 (1 + δ)、`δ = min(1, 4C)`（案 A1 の δ）で切り（切り方は、順 179 の `sub_ratio`：短い残りを前に足す処理は無い）、小区間ごとに形 P2。
  対照（順 179 の形を、同じ流しで出し直す）：MID（中点則）・MAG2（生成子の厳密な積分の指数の 2 段目）。
(1) 時間の次数：配置・物差し・参照・次数の定義は、順 179 と同じ（N = 16・帯の幅 5.5 セル・1 セル進んだ時刻・C = 1/4〜1/64・誤差 `|g − g_参照| ÷ |g₀|`・参照は、質量の割合 1.05 の小区間ごとの MAG2）。
  升目 ＝ 密度比 1e3・1e6 × 擾乱 L・S × 位置 0・k/7 の平均 の 8 つ。
(2) 重みなしの速度の最大：`max |u_i|`（ステップの終わりの値。C = 1/16。全てのステップ・全てのセル）÷ 始めの `max |u_i|`。形 P2A1 と、参照の流れ（半離散の系の厳密な解）で。密度比 1e3・1e6。
(3) 空間の次数（B の 7682665028）：同じ半離散の系（2 点の平均）の、**時間について厳密な解**（Radau・許容 1e-10）の、厳密な解（並進）に対する誤差。領域の長さ 1 を N = 16・32・64・128 セルに切る。
  帯：後ろの縁 `1/8 + φ/N`、幅 `5/16 + 1/(2N)`（縁の、セルの中の位相は、後ろ φ・前 φ + ½ で、格子に依らない）。φ = 0.2・0.5・0.8。速さ 1 で、長さ 1/8 だけ進む（終わりの位相は、始めと同じ）。
  運ばれる量 `u(x, t) = sin 2π(x − t)`。**比べる値は、制御体積ごとの、質量の重みの平均の厳密な値**（切られたセルでは、重い部分の値が効く：セルの中心の値ではない）。始めの値も同じ。
  ノルム：全体の L∞、縁から 1/16 の内の L∞、質量のノルム（`|g − g_厳密| ÷ |g_厳密|`）。密度比 1 と 1e3。次数は、位相ごとに、隣り合う格子の対（細かい 2 対を読む）。
**見込み・読み方・打ち切り（流す前に固定。見込みの量〔P2・P2A1 の誤差・速度の最大・空間の誤差〕は、試しで 1 度も計算していない）**
  見積もり：(か1) 時間：なめらかな区間は、隣を時間平均に置く形で 2 次。事象の在る区間は、核 `√(m_a/m)` の一様でなさ（割合 δ）× 隣の値の、小区間の中の変化（∝ 小区間の長さ）：小区間の長さの和は C なので、
       事象 1 つにつき `δ C`。`δ = 4C` で `C²`：全体で 2 次（順 186 の 186.6 節）。小区間なしでは、一様でなさが 1 の程度：事象 1 つにつき C：全体で 1 次の程度。
       (か2) 空間：密度比 1 では、2 点の平均は 2 次（位相の速さの誤差 `k²Δ²/6`）。**密度比 1e3 では、切られたセルの値は、質量の重心（重い部分の側へ、最大 Δ/2 ずれる）の値**：2 点の平均は、面でなく、
       重心どうしの中点の値を与える：切られたセルの両側の面で、面の値の誤差が `Δ u_x` の程度（縁が進んでも、ずれの符号は替わらない）。流体とともに動く所に、1 次の流束の誤差が居続ける（順 185 と同じ型）：
       **界面の近くの L∞ は、1 次の程度**、と見積もる（C の見込み〔面の質量の取り方〕とは、別の出所の候補）。
  P1（時間）：P2A1（密度比 1e3・擾乱 L・位置 0）の `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7`（見積もり 2）。
  P2（空間）：位相 0.5 の、細かい対（N = 64 → 128）の次数が、**密度比 1 の全体の L∞ で 1.8 以上、かつ、密度比 1e3 の縁の近くの L∞ で 1.5 以下**（見積もり 2 と 1）。
  読み方 (あ)（時間：測るだけの行 `time`。B の 3 つ）：読めた升目（P2A1 の誤差が `3 × 1e-8` 以上）が半分より少ない →「読めない」。P2A1 が、8 升目の全てで `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7` →
       「**届く**（切り方つきで）」。そうでなければ「**届かない**」：1.7 未満の升目と、その `p₁`・`p₂` を並べる（どこで落ちるか：密度比・擾乱・位置・粗い側か細かい側か）。P2（小区間なし）は、並べる（線は無い）。
  読み方 (い)（速度の最大：`umax`）：線は無い。P2A1 と参照の、倍率と、最大の在るセル（空になる制御体積か）を並べ、`√(密度比)` と比べる。
  読み方 (う)（空間：`space`）：密度比ごと・ノルムごとに、3 つの位相の全てで、細かい 2 対の次数が 1.7 以上 →「2 次を保つ」。どれかが 1.7 未満 →「保たない」（どのノルム・位相・対か）。
       密度比 1 が「保つ」でない時は、「読めない（道具）」。密度比 1e3 が「保たない」時は、出所の見込みを 1 行（調べは足さない：B の決め）。
  打ち切り：P1 が外れたら、`time` は 1 回 流して記録して、止める（順 186 の 6 節の 2 へは、進めない）。道具の行が外れたら、流さない。取り直しは、しない。
道具の行（`--tools`）
  (W1) 形 P2 の作り：1 区間の写像 G（`g_b = G g_a`）が直交（`GᵀG − I` ≤ 1e-11：補題 186-1 の β = ½）。運動量 `Σ m u` を保つ（≤ 1e-12 × 大きさ）。質量の収支の残り `|m_b − m_a − L (F_in − F_out)|` ≤ 1e-14
       （質量〔大きさ 1〕の丸め 2e-16 の数倍）。一様な場を保つ：`|P 1 − 1|` ≤ 1e-8（見積もり：一様な場の式は、収支の残り r に対して `r ÷ (√m_a + √m_b)²` だけずれる：軽い制御体積〔質量 1e-6〕で `2e-15 ÷ 4e-6 = 5e-10`。その 20 倍）。
       密度比 1e6・位置 3/7・C = 1/4 の全ての区間と、案 A1 の切り方の全ての小区間。
       〔流す前の試しでの直し（開示）：最初の下書きは、一様な場 ≤ 1e-12・質量の収支を「率」（÷ 小区間の長さ）で ≤ 1e-12。道具の行の試しで 2.0e-10・3.7e-09：**線が、丸めより厳しかった**（軽い制御体積の質量 1e-6 で割る分・短い小区間の長さで割る分を、
        線の見積もりに入れていなかった）。収支は、割らない形に、一様な場は、見積もりつきの線に替えた。`GᵀG − I`（4.4e-16）・運動量（9.4e-16）は、最初の線のまま当たり。この試しで見たのは、道具の行の量だけ。〕
  (W2) 時間について連続の極限：形 P2 を、区間ごとに等分 4096 個の小区間で流した 1 ステップ（C = 1/4）が、参照の写像に寄る（差 ≤ 1e-5。見積もり：等分 q 個の差は `1/q²` の程度：6e-8 × 大きさ）。密度比 1e3・位置 3/7。
  (W3 参照) 参照（順 179 の REF）と Radau（許容 1e-12）の差 ≤ 1e-8。密度比 1e3・1e6、位置 0・3/7、擾乱 L・S。空間の側：Radau の許容 1e-10 と 1e-12 の差 ≤ 1e-8（N = 32・密度比 1e3・位相 0.5）。
  (W4) 答えの分かっている行（時間）：この台本の流しで、順 179 の記録（密度比 1e3・擾乱 L・位置 0 の MAG2：C = 1/16 で 3.204e-06、MID：4.780e-02）を、1％ 以内で再現する。
  (W5) 答えの分かっている行（空間）：密度比 1 では、解は、位相の速さ `sin(kΔ)/(kΔ)`（k = 2π）で進む正弦（制御体積の平均の形のまま）：Radau の解との差 ≤ 1e-7（N = 16・32）。
       厳密な「質量の重みの平均」の式：密度比 1e3・N = 16 で、細かい数値の積分（1 セルを 4000 点）との差 ≤ 1e-6。
  (S1 感度) 物差しが次数を見る：MID の誤差（密度比 1e3・擾乱 L・位置 0・C = 1/16）が、MAG2 の 3 倍以上。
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


M179 = _load("m179_187", "482_179_skew_exact_kernel.py")
N, Ring, pieces, sub_ratio, g0, CS, APH = M179.N, M179.Ring, M179.pieces, M179.sub_ratio, M179.g0, M179.CS, M179.APH
RATIOS = (1e3, 1e6)
DREF = 1e-8
LG2 = 2.0 * math.log(2.0)


# ---------------------------------------------------------------- 形 P2（β = ½）
def p2_coefs(ma, mb, F, L):
    """1 区間の係数と、c の連立の行列。"""
    n = ma.size
    Fin = np.roll(F, 1)
    ra, rb = np.sqrt(ma), np.sqrt(mb)
    kb, ke = 2.0 * ra / (ra + rb), ra / rb
    wc, we = L / (ra + rb) ** 2, L / (rb * (ra + rb))
    i = np.arange(n)
    Nb = np.zeros((n, n))                                                    # (Nb c)_i = F_in c_{i−1} − F_out c_{i+1}
    Nb[i, (i - 1) % n] += Fin
    Nb[i, (i + 1) % n] -= F
    return kb, ke, wc, we, Nb


def p2_piece_u(ma, mb, F, L):
    """形 P2 の 1 区間の、u の写像 P（`u_b = P u_a`）と、時間平均の写像（`c = Cm u_a`）。"""
    n = ma.size
    kb, ke, wc, we, Nb = p2_coefs(ma, mb, F, L)
    Cm = np.linalg.solve(np.eye(n) - wc[:, None] * Nb, np.diag(kb))
    return np.diag(ke) + we[:, None] * (Nb @ Cm), Cm


def p2_piece(R, xa, xb):
    """`g_b = G g_a`（g = √m u）。"""
    ma, mb = R.mass(xa), R.mass(xb)
    P, _ = p2_piece_u(ma, mb, R.flux(0.5 * (xa + xb)), xb - xa)
    return np.sqrt(mb)[:, None] * P / np.sqrt(ma)[None, :]


def delta_a1(C):
    return min(1.0, 4.0 * C)


def step_p2(R, t0, t1, form, C):
    Q = np.eye(N)
    for ta, tb in pieces(R, t0, t1):
        pts = [ta, tb] if form == "P2" else sub_ratio(R, ta, tb, delta_a1(C))
        for xa, xb in zip(pts[:-1], pts[1:]):
            Q = p2_piece(R, xa, xb) @ Q
    return Q


def run(ratio, a, ic, form, C, track=False):
    """終わりの g（÷ 始めの大きさ）。track：ステップの終わりごとの `max |u|` も返す。"""
    R = Ring(ratio, a)
    g = g0(R, ic)
    n0 = float(np.linalg.norm(g))
    um0 = float(np.abs(g / np.sqrt(R.mass(0.0))).max())
    tr = []
    n = int(round(1.0 / C))
    for k in range(n):
        if form in ("P2", "P2A1"):
            g = step_p2(R, k * C, (k + 1) * C, form, C) @ g
        else:
            g = M179.step_map(R, k * C, (k + 1) * C, form) @ g
        if track:
            u = g / np.sqrt(R.mass((k + 1) * C))
            j = int(np.argmax(np.abs(u)))
            tr.append((float(np.abs(u[j])) / um0, j, (k + 1) * C, float(R.mass((k + 1) * C)[j])))
    return (g / n0, tr) if track else g / n0


def err(ratio, a, ic, form, C):
    return float(np.linalg.norm(run(ratio, a, ic, form, C) - M179.ref(ratio, a, ic)))


def _cell_job(arg):
    ratio, ic, form, cls = arg
    poss = (0.0,) if cls == "0" else APH
    return arg, [float(np.sqrt(np.mean([err(ratio, a, ic, form, C) ** 2 for a in poss]))) for C in CS]


def cells(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(8, len(args))) as pool:
        return dict(pool.imap_unordered(_cell_job, args, chunksize=1))


def orders(e):
    return math.log(e[0] / e[2]) / LG2, math.log(e[2] / e[4]) / LG2


# ---------------------------------------------------------------- 空間の次数の模型（格子 Nc。セルの単位：位置・時刻）
class RingX:
    def __init__(self, Nc, ratio, phi):
        self.n, self.eps, self.phi = Nc, 1.0 / ratio, phi
        self.lo0 = Nc / 8.0 + phi
        self.wb = 5.0 * Nc / 16.0 + 0.5
        self.k = 2.0 * math.pi / Nc

    def lohi(self, t):
        return self.lo0 + t, self.lo0 + t + self.wb

    def heavy(self, t):
        """セルごとの、重い部分の区間（周期のずらしごと）の並び。"""
        n = self.n
        lo, hi = self.lohi(t)
        i = np.arange(n, dtype=float)
        out = []
        for sh in (-n, 0, n):
            a, b = np.maximum(i, lo + sh), np.minimum(i + 1.0, hi + sh)
            out.append((a, np.maximum(a, b)))
        return out

    def mass(self, t):
        ov = sum(b - a for a, b in self.heavy(t))
        return self.eps + (1.0 - self.eps) * ov

    def flux(self, t):
        n = self.n
        lo, hi = self.lohi(t)
        x = np.arange(n, dtype=float) + 1.0
        ins = np.zeros(n, bool)
        for sh in (-n, 0, n):
            ins |= (x > lo + sh) & (x < hi + sh)
        return self.eps + (1.0 - self.eps) * ins

    def events(self, t0, t1):
        out = []
        for edge in (self.lo0, self.lo0 + self.wb):
            k = math.floor(edge + t0) + 1
            while k - edge < t1 - 1e-13:
                if k - edge > t0 + 1e-13:
                    out.append(k - edge)
                k += 1
        return sorted(out)

    def A(self, t, F):
        n = self.n
        m = self.mass(t)
        c = -F / (2.0 * np.sqrt(m * np.roll(m, -1)))
        Am = np.zeros((n, n))
        i = np.arange(n)
        Am[i, (i + 1) % n] += c
        Am[(i + 1) % n, i] -= c
        return Am

    def _isin(self, a, b, t):
        """∫_a^b sin(k(x − t)) dx。"""
        k = self.k
        return (np.cos(k * (a - t)) - np.cos(k * (b - t))) / k

    def uavg(self, t):
        """制御体積ごとの、質量の重みの平均の、厳密な値。"""
        i = np.arange(self.n, dtype=float)
        tot = self._isin(i, i + 1.0, t)
        hv = sum(self._isin(a, b, t) for a, b in self.heavy(t))
        return (self.eps * tot + (1.0 - self.eps) * hv) / self.mass(t)

    def near(self, t):
        """縁から、物理の長さ 1/16 の内のセル（中心）。"""
        n = self.n
        lo, hi = self.lohi(t)
        xc = np.arange(n) + 0.5
        d = np.minimum.reduce([np.abs((xc - e + n / 2.0) % n - n / 2.0) for e in (lo, hi)])
        return d <= n / 16.0


def space_run(Nc, ratio, phi, rtol=1e-10):
    R = RingX(Nc, ratio, phi)
    T = Nc / 8.0
    g = np.sqrt(R.mass(0.0)) * R.uavg(0.0)
    k = [0.0] + R.events(0.0, T) + [T]
    for ta, tb in zip(k[:-1], k[1:]):
        F = R.flux(0.5 * (ta + tb))
        g = solve_ivp(lambda t, y: R.A(t, F) @ y, (ta, tb), g, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, y: R.A(t, F)).y[:, -1]
    m = R.mass(T)
    u, ue = g / np.sqrt(m), R.uavg(T)
    nr = R.near(T)
    return {"linf": float(np.abs(u - ue).max()), "near": float(np.abs(u - ue)[nr].max()), "mass": float(np.linalg.norm(g - np.sqrt(m) * ue) / np.linalg.norm(np.sqrt(m) * ue)), "g": g, "R": R}


def _space_job(arg):
    r = space_run(*arg)
    return arg, {k: r[k] for k in ("linf", "near", "mass")}


NS = (16, 32, 64, 128)
PHIS = (0.2, 0.5, 0.8)
SR = (1.0, 1e3)
_SP = {}


def space_all():
    import multiprocessing as mp
    if not _SP:
        jobs = [(n, r, p) for r in SR for p in PHIS for n in NS]
        with mp.get_context("fork").Pool(8) as pool:
            _SP.update(dict(pool.imap_unordered(_space_job, sorted(jobs, key=lambda x: -x[0]), chunksize=1)))
    return _SP


def _refdiff(arg):
    ratio, a, ic = arg
    return arg, float(np.linalg.norm(M179.ref(ratio, a, ic) - M179.radau(ratio, a, ic)))


TOOLS = {
    "W1": {"長さ": "N = 16、密度比 1e6、位置 3/7、C = 1/4 の全ての区間と、案 A1 の切り方の全ての小区間"},
    "W2": {"長さ": "N = 16、密度比 1e3、位置 3/7、C = 1/4 の 1 ステップ目、区間ごとに等分 4096 個"},
    "W3 参照": {"長さ": "時間：N = 16、密度比 1e3・1e6、位置 0・3/7、擾乱 L・S、1 セル。空間：N = 32、密度比 1e3、位相 0.5、長さ 1/8"},
    "W4": {"長さ": "N = 16、密度比 1e3、擾乱 L、位置 0、C = 1/16、1 セル"},
    "W5": {"長さ": "N = 16・32、密度比 1、位相 0.5、長さ 1/8。平均の式：N = 16、密度比 1e3、位相 0.2、時刻 3 つ"},
    "S1 感度": {"長さ": "N = 16、密度比 1e3、擾乱 L、位置 0、C = 1/16、1 セル"},
}

TY = "1 次元の環・密度の帯の並進・2 点の平均（歪対称）の輸送・拘束なし。形 P2（自分の値は閉じた解・隣の値は時間平均。β = ½）"
_NOMIN = "該当しない：B の条件（#482 7682653913）で、見込みの量を、固定の前に試しで計算しない。見積もりは、順 186 の式と、順 179 の記録の数だけ"

PRED = {
    "P1（見積もり：(か1)。事象 1 つにつき δ C、δ = 4C）P2A1 の時間の次数は、粗い側・細かい側とも 1.7 以上": {
        "線": "密度比 1e3・擾乱 L・位置 0：P2A1 の `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7`",
        "見積もり": "なめらかな区間は 2 次。事象の在る区間は、核の一様でなさ δ × 小区間の長さの和 C：`δ = 4C` で `C²`。全体で 2",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻（位置 0：事象が、始めの時刻・ステップの境に在る配置。位置 k/7 は、測るだけの行 `time` で並べる）",
        "退化": "誤差が `3 × 1e-8` より小さい時は読めない（外れと数える）",
        "床": 100.0,                                                        # 読む量の最小（見積もり：2 次で、C = 1/64 に 1e-6 の程度）÷ 参照の限り 1e-8
        "型": [TY],
        "固定": {"格子": "N = 16", "帯": "幅 5.5 セル", "運ぶ値": "両側の平均", "拘束": "無い", "切り方": "質量の割合 1 + δ、δ = min(1, 4C)（順 179 の `sub_ratio`）"},
        "軸": {"密度比": [1e3], "位置": [0.0]},
        "最小": {TY: _NOMIN},
        "参照": {"道具": "W3 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 3.0 / 7.0]}},
        "切り方": "無い：全てのセルのノルム",
    },
    "P2（見積もり：(か2)。切られたセルの値は、質量の重心の値）空間：密度比 1 は 2 次、密度比 1e3 の縁の近くの L∞ は 1.5 以下": {
        "線": "位相 0.5・N = 64 → 128：密度比 1 の全体の L∞ の次数 ≥ 1.8、かつ、密度比 1e3 の、縁から 1/16 の内の L∞ の次数 ≤ 1.5",
        "見積もり": "密度比 1：位相の速さの誤差 `k²Δ²/6`（2 次）。密度比 1e3：切られたセルの両側の面で、面の値の誤差 `Δ u_x` の程度が、流体とともに動く所に居続ける：1 次の程度",
        "感度": "S1 感度",
        "時刻": "長さ 1/8 だけ進んだ時刻（縁の位相は、始めと同じ：φ と φ + ½。位相 0.2・0.8 は、測るだけの行 `space` で並べる）",
        "退化": "密度比 1 の次数が 1.8 未満なら、外れ（道具の側）",
        "床": 1000.0,                                                       # 読む量の最小（密度比 1・N = 128 の誤差：`k²Δ² × (2π/8) /6` ≈ 3e-5）÷ 時間の積分の限り 1e-8 の、1/3
        "型": [TY],
        "固定": {"領域": "長さ 1・周期", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "比べる値": "制御体積ごとの、質量の重みの平均の厳密な値"},
        "軸": {"密度比": [1.0, 1e3], "格子": [64, 128]},
        "最小": {TY: _NOMIN},
        "参照": {"道具": "W3 参照", "範囲": {"密度比": [1.0, 1e3, 1e6], "格子": [16, 32, 64, 128]}},
        "切り方": "無い：全てのセル（縁の近くの L∞ は、縁から物理の長さ 1/16 の内のセル：読む範囲の定義で、量を切り分ける読みではない）",
    },
}


def tools():
    import multiprocessing as mp
    ok = {}
    R6 = Ring(1e6, 3.0 / 7.0)
    w = [0.0, 0.0, 0.0, 0.0]
    nsub, lmin = 0, 1.0
    for k in range(4):
        for ta, tb in pieces(R6, k * 0.25, (k + 1) * 0.25):
            for pts in ([ta, tb], sub_ratio(R6, ta, tb, delta_a1(0.25))):
                for xa, xb in zip(pts[:-1], pts[1:]):
                    nsub += 1
                    ma, mb, F = R6.mass(xa), R6.mass(xb), R6.flux(0.5 * (xa + xb))
                    G = p2_piece(R6, xa, xb)
                    P, _ = p2_piece_u(ma, mb, F, xb - xa)
                    w[0] = max(w[0], float(np.abs(G.T @ G - np.eye(N)).max()))
                    w[1] = max(w[1], float(np.abs(mb @ P - ma).max()) / float(ma.max()))
                    w[2] = max(w[2], float(np.abs(P @ np.ones(N) - 1.0).max()))
                    w[3] = max(w[3], float(np.abs(mb - ma - (xb - xa) * (np.roll(F, 1) - F)).max()))
                    lmin = min(lmin, xb - xa)
    ok["W1"] = w[0] <= 1e-11 and w[1] <= 1e-12 and w[2] <= 1e-8 and w[3] <= 1e-14
    print("(W1) 形 P2 の 1 区間（%d 個。いちばん短い長さ %.1e）：`GᵀG − I` %.1e、運動量 %.1e、一様な場 %.1e（線 1e-8）、質量の収支の残り %.1e（線 1e-14）  %s" % (nsub, lmin, w[0], w[1], w[2], w[3], "当たり" if ok["W1"] else "外れ"), flush=True)
    R3 = Ring(1e3, 3.0 / 7.0)
    Q = np.eye(N)
    for ta, tb in pieces(R3, 0.0, 0.25):
        xs = np.linspace(ta, tb, 4097)
        for xa, xb in zip(xs[:-1], xs[1:]):
            Q = p2_piece(R3, xa, xb) @ Q
    d2 = float(np.abs(Q - M179.step_map(R3, 0.0, 0.25, "REF")).max())
    ok["W2"] = d2 <= 1e-5
    print("(W2) 形 P2 を等分 4096 個で流した 1 ステップ − 参照の写像：%.1e（線 1e-5）  %s" % (d2, "当たり" if ok["W2"] else "外れ"), flush=True)
    keys = [(1e3, 0.0), (1e3, 3.0 / 7.0), (1e6, 0.0), (1e6, 3.0 / 7.0)]
    dr, outs = 0.0, []
    with mp.get_context("fork").Pool(8) as pool:
        rd = dict(pool.imap_unordered(_refdiff, [(ratio, a, ic) for ratio, a in keys for ic in ("L", "S")], chunksize=1))
    for ratio, a in keys:
        for ic in ("L", "S"):
            d = rd[(ratio, a, ic)]
            dr = max(dr, d)
            outs.append("%g・%.2f・%s %.1e" % (ratio, a, ic, d))
    with mp.get_context("fork").Pool(2) as pool:
        ga, gb = pool.starmap(space_run, [(32, 1e3, 0.5, 1e-10), (32, 1e3, 0.5, 1e-12)])
    dsp = float(np.linalg.norm(ga["g"] - gb["g"]) / np.linalg.norm(gb["g"]))
    ok["W3 参照"] = dr <= DREF and dsp <= 1e-8
    print("(W3 参照) 時間：参照 − Radau：%s（最大 %.1e）。空間：Radau の許容 1e-10 と 1e-12 の差 %.1e（線 1e-8）  %s" % ("｜".join(outs), dr, dsp, "当たり" if ok["W3 参照"] else "外れ"), flush=True)
    e_m2, e_mid = err(1e3, 0.0, "L", "MAG2", 1.0 / 16), err(1e3, 0.0, "L", "MID", 1.0 / 16)
    ok["W4"] = abs(e_m2 / 3.204e-06 - 1.0) <= 0.01 and abs(e_mid / 4.780e-02 - 1.0) <= 0.01
    print("(W4) 順 179 の記録の再現（密度比 1e3・擾乱 L・位置 0・C = 1/16）：MAG2 %.3e（記録 3.204e-06）、MID %.3e（記録 4.780e-02）  %s" % (e_m2, e_mid, "当たり" if ok["W4"] else "外れ"), flush=True)
    w5 = 0.0
    for Nc in (16, 32):
        r = space_run(Nc, 1.0, 0.5)
        Rx = r["R"]
        T = Nc / 8.0
        kk = Rx.k
        cnum = math.sin(kk) / kk
        xc = np.arange(Nc, dtype=float)
        ex = (np.cos(kk * (xc - cnum * T)) - np.cos(kk * (xc + 1.0 - cnum * T))) / kk        # セルの平均の形のまま、位相の速さ c_num
        w5 = max(w5, float(np.abs(r["g"] - ex).max()))
    Rq = RingX(16, 1e3, 0.2)
    w5b = 0.0
    for t in (0.0, 0.37, 1.9):
        xs = (np.arange(16 * 4000) + 0.5) / 4000.0
        lo, hi = Rq.lohi(t)
        inb = np.zeros(xs.size, bool)
        for sh in (-16, 0, 16):
            inb |= (xs > lo + sh) & (xs < hi + sh)
        rho = np.where(inb, 1.0, Rq.eps)
        uu = np.sin(Rq.k * (xs - t))
        num = (rho * uu).reshape(16, 4000).sum(axis=1) / rho.reshape(16, 4000).sum(axis=1)
        w5b = max(w5b, float(np.abs(num - Rq.uavg(t)).max()))
    ok["W5"] = w5 <= 1e-7 and w5b <= 1e-6
    print("(W5) 密度比 1：Radau の解 − 位相の速さ `sin(kΔ)/(kΔ)` の正弦：%.1e（線 1e-7）。質量の重みの平均の式 − 数値の積分：%.1e（線 1e-6）  %s" % (w5, w5b, "当たり" if ok["W5"] else "外れ"), flush=True)
    ok["S1 感度"] = e_mid >= 3.0 * e_m2
    print("(S1 感度) MID の誤差 %.3e、MAG2 の誤差 %.3e（比 %.1f）  %s" % (e_mid, e_m2, e_mid / e_m2, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def _slope(a, b):
    return math.log(a / b) / math.log(2.0)


def main():
    keys = list(PRED)
    e = cells([(1e3, "L", "P2A1", "0")])[(1e3, "L", "P2A1", "0")]
    if min(e[0], e[2], e[4]) < 3.0 * DREF:
        h1, wd = False, "読めない（参照）"
    else:
        p1, p2 = orders(e)
        h1 = p1 >= 1.7 and p2 >= 1.7
        wd = "p₁ %.2f・p₂ %.2f（線 1.7 以上）" % (p1, p2)
    print("P1：P2A1 の誤差（密度比 1e3・擾乱 L・位置 0。C = 1/4〜1/64）%s：%s  %s" % ("・".join("%.3e" % x for x in e), wd, "当たり" if h1 else "外れ"))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(4) as pool:
        sp = dict(pool.imap_unordered(_space_job, [(128, 1.0, 0.5), (128, 1e3, 0.5), (64, 1.0, 0.5), (64, 1e3, 0.5)], chunksize=1))
    s1 = _slope(sp[(64, 1.0, 0.5)]["linf"], sp[(128, 1.0, 0.5)]["linf"])
    s3 = _slope(sp[(64, 1e3, 0.5)]["near"], sp[(128, 1e3, 0.5)]["near"])
    h2 = s1 >= 1.8 and s3 <= 1.5
    print("P2：空間（位相 0.5・N = 64 → 128）：密度比 1 の全体の L∞ %.3e → %.3e（次数 %.2f：線 1.8 以上）、密度比 1e3 の縁の近くの L∞ %.3e → %.3e（次数 %.2f：線 1.5 以下）  %s" % (
        sp[(64, 1.0, 0.5)]["linf"], sp[(128, 1.0, 0.5)]["linf"], s1, sp[(64, 1e3, 0.5)]["near"], sp[(128, 1e3, 0.5)]["near"], s3, "当たり" if h2 else "外れ"))
    return {keys[0]: bool(h1), keys[1]: bool(h2)}


REC179 = {(1e3, "L", "0"): ((0.67, 0.85), (2.68, 2.77)), (1e3, "L", "ph"): ((0.78, 0.95), (2.75, 2.74)), (1e3, "S", "0"): ((0.67, 0.84), None), (1e3, "S", "ph"): ((0.56, 0.86), None)}
# 記録：`design/482_179_skew_exact_kernel.md` の 179.3 節の表（MID・MAG2 の p₁・p₂。None ＝ 読めない）。密度比 1e6 は、この流しで出し直す


def measure_time():
    """測るだけ（187.2 節。読み方 (あ)）：P2・P2A1・MID・MAG2 × 密度比 1e3・1e6 × 擾乱 2 つ × 位置 2 種の、誤差（C = 1/4〜1/64）と次数。できあがりの語。小区間の数。"""
    cl = [(ratio, ic, cls) for ratio in RATIOS for ic in ("L", "S") for cls in ("0", "ph")]
    res = cells([(r, ic, f, cls) for r, ic, cls in cl for f in ("P2", "P2A1", "MID", "MAG2")])
    okc, rd = {}, 0
    for r, ic, cls in cl:
        print("密度比 %g・擾乱 %s・%s" % (r, ic, "位置 0" if cls == "0" else "位置 k/7 の平均"))
        for f in ("P2", "P2A1", "MID", "MAG2"):
            e = res[(r, ic, f, cls)]
            if min(e[0], e[2], e[4]) < 3.0 * DREF:
                p, wd = None, "読めない（参照）"
            else:
                p = orders(e)
                wd = "p₁ %.2f・p₂ %.2f%s" % (p[0], p[1], "" if min(p) >= 1.7 else "　← 1.7 未満")
            if f == "P2A1":
                okc[(r, ic, cls)] = p
                rd += p is not None
            print("    %-5s｜誤差 %s｜%s" % (f, "・".join("%.3e%s" % (x, "*" if x < 3.0 * DREF else "") for x in e), wd), flush=True)
    nm = lambda c: "%g・%s・%s" % (c[0], c[1], "位置 0" if c[2] == "0" else "k/7")       # noqa: E731
    if rd < len(cl) / 2.0:
        word = "読めない（読めた升目 %d ÷ %d）" % (rd, len(cl))
    elif all(p is not None and min(p) >= 1.7 for p in okc.values()):
        word = "届く（切り方つきで：P2A1 が、8 升目の全てで p₁・p₂ ≥ 1.7）"
    else:
        word = "届かない：1.7 未満（か、読めない）の升目 ＝ %s" % "｜".join("%s %s" % (nm(c), ("%.2f・%.2f" % p) if p else "読めない") for c, p in okc.items() if p is None or min(p) < 1.7)
    print("できあがりの語（読み方 (あ)）：%s" % word)
    R3 = Ring(1e3, 3.0 / 7.0)
    R6 = Ring(1e6, 3.0 / 7.0)
    for R, nmr in ((R3, "1e3"), (R6, "1e6")):
        print("1 ステップの小区間の数（P2A1。密度比 %s・位置 3/7。C = 1/4〜1/64）：%s｜P2（小区間なし：事象で分けるだけ）：%s" % (nmr, "・".join(
            "%.2f" % (sum(len(sub_ratio(R, ta, tb, delta_a1(C))) - 1 for k in range(int(round(1.0 / C))) for ta, tb in pieces(R, k * C, (k + 1) * C)) * C) for C in CS), "・".join(
            "%.2f" % (sum(len(pieces(R, k * C, (k + 1) * C)) for k in range(int(round(1.0 / C)))) * C) for C in CS)))


def measure_umax():
    """測るだけ（187.3 節。読み方 (い)）：重みなしの速度の最大（ステップの終わりの値。C = 1/16）÷ 始めの最大。P2A1 と、参照の流れ（REF を同じステップで）。密度比 1e3・1e6、擾乱 L・S、位置 0・3/7。"""
    for ratio in RATIOS:
        for ic in ("L", "S"):
            for a in (0.0, 3.0 / 7.0):
                outs = []
                for f in ("P2A1", "REF"):
                    _g, tr = run(ratio, a, ic, f, 1.0 / 16, track=True)
                    mx = max(tr, key=lambda x: x[0])
                    outs.append("%s：%.2f 倍（セル %d・時刻 %.4f・その質量 %.2e）" % (f, mx[0], mx[1], mx[2], mx[3]))
                print("密度比 %g（√ ＝ %.1f）・擾乱 %s・位置 %.2f：%s" % (ratio, math.sqrt(ratio), ic, a, "｜".join(outs)), flush=True)


def measure_space():
    """測るだけ（187.4 節。読み方 (う)）：半離散の系（2 点の平均）の、時間について厳密な解の、空間の誤差と次数。密度比 1・1e3 × 位相 3 つ × N = 16〜128。"""
    sp = space_all()
    verdict = {}
    for r in SR:
        print("密度比 %g" % r)
        for key, lab in (("linf", "全体の L∞"), ("near", "縁から 1/16 の内の L∞"), ("mass", "質量のノルム")):
            good = True
            for p in PHIS:
                e = [sp[(n, r, p)][key] for n in NS]
                sl = [_slope(a, b) for a, b in zip(e[:-1], e[1:])]
                good = good and min(sl[-2:]) >= 1.7
                print("    %s・位相 %.1f｜誤差 %s｜次数 %s" % (lab, p, "・".join("%.3e" % x for x in e), "・".join("%.2f" % x for x in sl)), flush=True)
            verdict[(r, key)] = good
    tool_ok = all(verdict[(1.0, k)] for k in ("linf", "near", "mass"))
    if not tool_ok:
        print("できあがりの語（読み方 (う)）：読めない（道具：密度比 1 が 2 次を保っていない：%s）" % "・".join(k for k in ("linf", "near", "mass") if not verdict[(1.0, k)]))
    else:
        bad = [k for k in ("linf", "near", "mass") if not verdict[(1e3, k)]]
        print("できあがりの語（読み方 (う)）：密度比 1 は 2 次を保つ。密度比 1e3 は、%s" % ("2 次を保つ（3 つのノルム・3 つの位相・細かい 2 対）" if not bad else "保たない（細かい 2 対のどれかが 1.7 未満のノルム：%s）" % "・".join(
            {"linf": "全体の L∞", "near": "縁の近くの L∞", "mass": "質量のノルム"}[k] for k in bad)))


if __name__ == "__main__":
    entry12(tools, main, {"time": measure_time, "umax": measure_umax, "space": measure_space}, PRED, TOOLS, __file__)
