"""#482 順 176（B の 7669947078。ユーザーの指示その 119。行：G2・G7）：G2 の次の定式化の案 A・B の、式の確かめと、いちばん小さい模型での下見。`design/482_176_next_time_form.md`。門つき（`_template.entry12`）。
**方式（同一性）**：流すのは、(I) 流束を止めた 1 ステップの、小さい拘束つきの線形の系（制御体積 8・拘束 3、と、自由度 1 の「結ばれた組」）と、(II) 既に在る帯の並進の模型
  （N = 32・提供側の値・粘性 0：`482_125`〜`482_128` の部品を呼ぶ。格子・質量・発散は、試作の MAC・VOF を読んだ物）。**CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。**
  新しい時間の形の「案」の下見で、採用の提案ではない。凍結した形には入っていない。安定の為の散逸は足していない。
式（176.1〜176.3 節）
  (E1) 圧力を消した式：`u(θ) = 𝒫(θ) Q(θ)`、`Q(θ) = M₀u₀ + T U(θ)`、`U(θ) = ∫₀^θ u`、`𝒫(θ) = Z(ZᵀM(θ)Z)⁻¹Zᵀ`（補題 133-1 の、途中の時刻の形）。
  (E2) 低階の分け：質量が変わる制御体積の集合 S（`M(θ) = M_ref + (θ − θ_ref) E ΔM_S Eᵀ`）について
       `𝒫(θ) = 𝒫_ref − 𝒫_ref E [((θ − θ_ref) ΔM_S)⁻¹ + K]⁻¹ Eᵀ 𝒫_ref`、`K = Eᵀ𝒫_ref E`。
  (E3) 案 B の 1 ステップのエネルギーの式：`E₁ − E₀ = ΔQᵀū − ½ ∫₀¹ u(θ)ᵀ ΔM u(θ) dθ`（`Q` を θ の 1 次式に置いた時。`ū = ∫𝒫Q`、`ΔQ = Q₁ − Q₀`、`u(θ) = 𝒫(θ)Q(θ)`）。
  案 A（幾何的に細かくする小区間）：形 Pπ の小区間を、「どの制御体積の質量も、1 つの小区間で (1 + δ) 倍より多く変わらない」ように切る（等分でない）。
  案 B（運動量の形・有理の重み）：`⟨u⟩ = 𝒫̄₀ M₀u₀ + 𝒫̄₁ T⟨u⟩`、`𝒫̄_j = ∫₀¹ θ^j 𝒫(θ) dθ`、`u₁ = 𝒫(1)(M₀u₀ + T⟨u⟩)`。`𝒫̄_j` は、厳密（固有値の分解）か、案 A の切り方の上の中点の求積。
  案 C〔段 2 で足した：案 A・B の測るだけの行を読んだ後。下の (カ)(キ) と見込み P3 は、案 C を 1 度も流す前に固定〕（等式の形の中点則を、同じ切り方の小区間で）：
       定理 172-1 の形（`g = √m u` の中点則。`S = ½(s_j + s_{j+1})`、拘束は `ū ∈ ker D`、終わりに質量の内積で射影：`482_125` の `BandF.step` の "A1m"）を、案 A の切り方の小区間ごとに当てる。
       運ぶ値は、両側の平均（θ = 0：等式の形。提供側の輸送に頼らない）と、提供側（θ = 1：対照）。
  案 D〔段 3 で足した：案 C の測るだけの行を読んだ後。下の (ク)(ケ)(コ) は、案 D を 1 度も流す前に固定〕（圧力を消した式を、小区間ごとに厳密に）：
       案 B の式を、案 A の切り方の小区間ごとに当てる：小区間 j で `⟨u⟩_j = 𝒫̄₀ʲ Q_j + 𝒫̄₁ʲ T_j⟨u⟩_j`、`Q_{j+1} = Q_j + T_j⟨u⟩_j`（`𝒫̄ʲ`：その小区間の質量の 1 次式についての、厳密な値。
       `T_j`：運ぶ行列 × 小区間の幅）。終わりに `u₁ = 𝒫(1) Q`。小区間の間に射影は要らない（Q が運ぶ）。運ぶ行列 `T = L + ½ diag(M₁ − M₀)`（L：`BandF.Lfull`。両側の平均でも提供側でもよい：
       **提供側の値の閉じた解〔核〕を使わない**）。小区間 1 個・提供側なら、案 B と同じ。
**打ち切りの条件（流す前に固定。測るだけの行の読み方）**
  (ア) 結ばれた組（A = 250・μ = 1）で、案 A（δ = 1）の渡す値の差が、同じ数の等分の小区間の差の 1/10 以下にならなければ：案 A の見込み（費用が密度比の対数）を外す。
  (イ) 帯の模型（密度比 1e3・擾乱 L・C = 1/4〜1/32）で、案 A（δ = 1/2）の逐次の差の比 2 つのどちらかが 3.3 より小さければ：案 A を「実用の刻みで 2 次に読める」とは言わない。
  (ウ) 見込み P2（案 A の 1 ステップのノルム）が外れたら：補題の延ばし方（176.4 節）か台本の誤り。案 A の結論は出さない。
  (エ) 小さい系（物理の型・A ≥ 25）で、案 B（厳密な `𝒫̄`）の渡す値の誤差が、形 P の誤差の 0.3 倍以下にならなければ：案 B の置き方（Q を 1 次式に）を外す。
  (オ) 帯の模型で、案 B の 1 ステップのノルム − 1 が丸めの線を超えたら：「案 B は、そのままでは M4（質量のノルムで増幅しない）を満たさない」と書く（(E3) の分散の項の現れ）。
  (カ)〔段 2〕帯の模型（密度比 1e3・擾乱 L・両側の平均・C = 1/4〜1/32）で、案 C（δ = 1/2）の逐次の差の比 2 つのどちらかが 3.3 より小さければ：案 C を「実用の刻みで 2 次に読める」とは言わない。
  (キ)〔段 2〕同じ組で、案 C（δ = 1/2）の、参照（等分 128 個の小区間の中点則）との差が、小区間なしの中点則の差の 0.3 倍以下にならなければ：案 C を外す。
  (ク)〔段 3〕帯の模型（密度比 1e3・擾乱 L・両側の平均・C = 1/4〜1/32）で、案 D（δ = 1/2）の逐次の差の比 2 つのどちらかが 3.3 より小さければ：案 D を「実用の刻みで 2 次に読める」とは言わない。
  (ケ)〔段 3〕同じ組で、案 D（δ = 1/2）の、参照（等分 128 個の案 D）との差が、小区間なしの案 D の差の 0.3 倍以下にならなければ：案 D を外す。
  (コ)〔段 3〕案 D の 1 ステップのノルム − 1 が丸めの線を超えたら：「案 D は、そのままでは M4 を満たさない」と書く（証明は持っていない：見込みは置かない）。
道具の行（`--tools`）
  (K1) (E1)：物理の型の小さい系（A = 25）で、時刻ごとに解いた解（`solve_ivp`・Radau・相対 1e-11）の `u(θ)`（θ = 0.3・1）と、`𝒫(θ)(M₀u₀ + T U(θ))` の差 ÷ 大きさ ≤ 1e-6。
  (K2) (E2)：同じ系（S ＝ 満ち始めと空になる 2 つ）で、θ = 0.37・1 の `𝒫(θ)` と、右辺の差 ÷ 大きさ ≤ 1e-9（基準は終わりの質量）。
  (S0 感度) 既知の違反：(E1) の `𝒫(θ)` を `𝒫(0)` に替えると、差 ≥ 1e-3。(E2) の K を落とすと、差 ≥ 1e-3（物差しが、式の中身を見る）。
  (K3) (E3)：案 B の 1 ステップ（厳密な `𝒫̄`）で、左辺と右辺（Gauss の求積）の差 ÷ `E₀` ≤ 1e-8。
  (K4) 既知の答え（#518 の 129.3 節の記録）：結ばれた組（A = 250・μ = 1）の、等分の小区間 q = 1・16・256 の渡す値の差が 9.234e-03・1.299e-03・4.891e-06（相対 2e-3 以内）。
  (K5) 小さい系：小区間 1 個の形 Pπ ＝ 形 P（差 ≤ 1e-12）。A = 2.5 で、等分 4096 個の形 Pπ の渡す値が、時刻ごとに解いた解に寄る（差 ÷ 大きさ ≤ 1e-4）。`solve_ivp` と RK4（4000 段）の差 ≤ 1e-7（A = 2.5）。
  (K6) 帯の模型：切り方を等分（q = 4）にした時、既に在る `482_128` の `Sub.p_pi` と同じ写像（差 ≤ 1e-10）。記録の再現：形 P の逐次の差の比（密度比 1e3・擾乱 L）が 3.14・2.44（±0.02）。
  (K7)〔段 2〕帯の模型の中点則：切り方を「小区間 1 個」にした時、既に在る `482_125` の `BandF.step`（"A1m"・拘束つき）と同じ写像（差 ≤ 1e-10。θ = 0・1）。
       記録の再現（#518 の 88.1 節）：両側の平均・拘束つき・密度比 1e3・擾乱 L の逐次の差の比（C = 1/4 → 1/32）が 1.04・0.98（±0.02）。
  (K8)〔段 3〕案 D の作り：提供側で `L + ½ diag(M₁ − M₀) = −G_F`（`482_127` の `Step.GF`。差 ÷ 大きさ ≤ 1e-10）。小区間 1 個・提供側の案 D ＝ 案 B（写像の差 ≤ 1e-9）。
  (S1 感度) 結ばれた組：等分 q = 8 と 16 の差の比が 1.1 以上（物差しが、小区間の数を見る）。
  (S2 感度) 帯の模型：質量を入れない射影（既知の違反：`482_127` の `Rbad`）の 1 ステップのノルム − 1 が 1e-3 以上（物差しが、ノルムの増えを見る）。
  (M0) 最小の組（印字だけ）：結ばれた組（A = 250・μ = 1）の、案 A（δ = 1・1/2・1/4）の小区間の数と、渡す値の差。
見込み：下の PRED（証明の行だけ：P1 ＝ (E1)(E2)、P2 ＝ 案 A のノルム、P3〔段 2〕＝ 案 C のノルム）。案 A・B・C の出来は、測るだけの行（`tied`・`phys`・`band`・`bandn`・`bandc`）：見込みは置かず、上の打ち切りの条件で読む。
〔記録〕段 3（commit 4728dba）：道具の行 当たり（K8 を含む）。測るだけの行 `bandd` を流した。**(ク) に当たった**（案 D・δ = 1/2・密度比 1e3・L・両側の平均：比 0.15・1.01）。(ケ) は当たらない（0.005 倍）。
  **(コ) に当たった**（両側の平均：案 D のノルム − 1 が +7.8e-3〔δ = 1/2〕・+1.14〔小区間なし〕。提供側では丸め）。
〔段 4：測るだけの行 `eig` を 1 本足す。読み方を、流す前に固定〕仮説 H-osc：「両側の平均（歪対称）の輸送は、密度の跳びの所に、減らずに振動する速い成分（1 ステップあたりの角振動数が `(C/2)√密度比` の程度）を持つ。
  提供側は、その成分を持たない（速い成分は、減る側）」。読み方：流束を止めた 1 ステップ（k = 0・θ = 0）の、拘束つきの式 `𝓜 y′ = Zᵀ(T − ΔM)Z y` の固有値 λ（1 ステップを単位）で、
  両側の平均の `max|Im λ|` が `(C/2)√密度比` の 0.3〜3 倍（密度比 1e2・1e3・1e4、C = 1/4・1/16 の 6 組とも）、かつ、提供側の `max|Im λ|` が、その 0.3 倍以下なら、仮説を「模型で見えた」と書く。
  どちらかが外れたら、仮説は書かない（出所は分からない、と書く）。
〔記録〕段 2（commit 127140d）：道具の行 当たり（K7 を含む）。読む行 P1〜P3 当たり。測るだけの行 `bandc` を流した。**(カ) に当たった**（案 C・δ = 1/2・密度比 1e3・L・両側の平均：比 0.18・2.10）：
  案 C を「実用の刻みで 2 次に読める」とは言わない。(キ) は当たらない（参照との差は、小区間なしの 0.012 倍）。
〔記録〕段 1（commit 75884b4）：道具の行 10 本 当たり。読む行 P1・P2 当たり。測るだけの行 `tied`・`phys`・`band`・`bandn` を流した。(ア)(イ)(ウ) は当たらない（案 A は残る）。(エ) に当たった（案 B は外す）。(オ) は当たらない。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_P128 = None


def p128():
    """帯の模型の部品（試作を読む）。要る時にだけ読み込む。"""
    global _P128
    if _P128 is None:
        _P128 = _load("p128_176", "482_128_pressure_in_step.py")
    return _P128


CQ = 0.25


# ---------------------------------------------------------------- 係数（形 P）
def w_fun(a, b):
    """`W(a, b) = [1 − (1 + s)^{−b/s}]/b`（s = a − b。極限を含む）。配列。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = a - b
    Lg = np.where(np.abs(s) < 1e-9, 1.0 - 0.5 * s, np.log1p(s) / np.where(np.abs(s) < 1e-9, 1.0, s))
    big = np.abs(b) > 1e-12
    return np.where(big, -np.expm1(-b * Lg) / np.where(big, b, 1.0), Lg)


def partition(m0, m1, delta):
    """案 A の切り方：どの制御体積の質量も、1 つの小区間で (1 + δ) 倍より多く変わらない（増える側も、減る側も）。返す：θ の列（0 から 1）。"""
    dm = m1 - m0
    th, out = 0.0, [0.0]
    while th < 1.0 - 1e-14:
        m = m0 + th * dm
        up = np.where(dm > 0, delta * m / np.where(dm > 0, dm, 1.0), np.inf)
        dn = np.where(dm < 0, delta * m / ((1.0 + delta) * np.where(dm < 0, -dm, 1.0)), np.inf)
        step = float(min(up.min(), dn.min(), 1.0 - th))
        if 1.0 - th - step < 0.25 * step:
            step = 1.0 - th
        th = min(1.0, th + step)
        out.append(th)
    return np.array(out)


def uniform(q):
    return np.linspace(0.0, 1.0, q + 1)


# ---------------------------------------------------------------- (I) 小さい系
class Phys:
    """物理の型の小さい拘束つきの系（1 ステップ・流束は止めてある・入る値 c は与えた定数）。
    制御体積：0 ＝ 満ち始め（質量 1、入る流束 A、出る流束 0）、1 ＝ 空になる（質量 1 + A、入る C、出る A + C/2）、2〜4 ＝ 軽い（質量 1、入る・出る C）、
    5〜7 ＝ 重い（質量 A/C、入る・出る A）。拘束：乱数の 3 本。`A = C × 密度比` に当たる。"""

    def __init__(self, A, seed=0, n=8, nc=3):
        rng = np.random.default_rng(seed)
        r = A / CQ
        self.n = n
        self.m0 = np.array([1.0, 1.0 + A, 1.0, 1.0, 1.0, r, r, r])
        self.Fin = np.array([A, CQ, CQ, CQ, CQ, A, A, A])
        self.Fout = np.array([0.0, A + CQ / 2, CQ, CQ, CQ, A, A, A])
        self.m1 = self.m0 + self.Fin - self.Fout
        D = rng.standard_normal((nc, n))
        self.Z = np.linalg.svd(D)[2][nc:].T
        self.c = rng.standard_normal(n)
        self.u0 = self.Z @ rng.standard_normal(n - nc)

    def mass(self, th):
        return self.m0 + th * (self.m1 - self.m0)

    def P(self, th):
        Z, m = self.Z, self.mass(th)
        return Z @ np.linalg.solve((Z.T * m[None, :]) @ Z, Z.T)

    def resolved(self, dense=()):
        """時刻ごとに解いた解。返す：(⟨u⟩, u(1), {θ: (u(θ), U(θ))})。"""
        Z, c, Fin = self.Z, self.c, self.Fin
        nz = Z.shape[1]

        def rhs(th, w):
            y = w[:nz]
            m = self.mass(th)
            u = Z @ y
            yd = np.linalg.solve((Z.T * m[None, :]) @ Z, Z.T @ (Fin * (c - u)))
            return np.concatenate([yd, u])

        y0 = np.linalg.lstsq(Z, self.u0, rcond=None)[0]
        sol = solve_ivp(rhs, (0.0, 1.0), np.concatenate([y0, np.zeros(self.n)]), method="Radau", rtol=1e-11, atol=1e-13, dense_output=True)
        w1 = sol.y[:, -1]
        out = {}
        for th in dense:
            w = sol.sol(th)
            out[th] = (Z @ w[:nz], w[nz:])
        return w1[nz:], Z @ w1[:nz], out

    def end_from(self, ubar):
        """補題 133-1：`u(1) = 𝒫(1)(M₀u₀ + T⟨u⟩)`、`T⟨u⟩ = F_in c − F_out⟨u⟩`。"""
        return self.P(1.0) @ (self.m0 * self.u0 + self.Fin * self.c - self.Fout * ubar)

    def p_pi(self, ths):
        """形 Pπ（小区間の端 ths。1 個なら形 P）。返す：(⟨u⟩, u(1))。"""
        Z, c = self.Z, self.c
        u, ubar = self.u0.copy(), np.zeros(self.n)
        for j in range(len(ths) - 1):
            w = ths[j + 1] - ths[j]
            mj, mn = self.mass(ths[j]), self.mass(ths[j + 1])
            a, b = self.Fin * w / mj, self.Fout * w / mj
            W = w_fun(a, b)
            X = (1.0 - W) / (self.Fin * w)
            v = Z @ np.linalg.solve((Z.T / X[None, :]) @ Z, Z.T @ ((W * u + (1.0 - W) * c) / X))
            ubar += w * v
            u = Z @ np.linalg.solve((Z.T * mn[None, :]) @ Z, Z.T @ (mj * u + self.Fin * w * c - self.Fout * w * v))
        return ubar, u

    def moments(self, ths=None):
        """`𝒫̄₀ = ∫𝒫`、`𝒫̄₁ = ∫θ𝒫`。ths = None：厳密（固有値の分解）。ths：その切り方の上の、中点の求積。"""
        Z = self.Z
        if ths is not None:
            P0, P1 = np.zeros((self.n, self.n)), np.zeros((self.n, self.n))
            for j in range(len(ths) - 1):
                w, tm = ths[j + 1] - ths[j], 0.5 * (ths[j] + ths[j + 1])
                Pm = self.P(tm)
                P0 += w * Pm
                P1 += w * tm * Pm
            return P0, P1
        return pencil_moments(Z, self.m0, self.m1)

    def form_b(self, ths=None):
        """案 B。返す：(⟨u⟩, u(1))。"""
        P0, P1 = self.moments(ths)
        ubar = np.linalg.solve(np.eye(self.n) + P1 * self.Fout[None, :], P0 @ (self.m0 * self.u0) + P1 @ (self.Fin * self.c))
        return ubar, self.end_from(ubar)


def pencil_moments(Z, m0, m1):
    """`∫₀¹ θ^j Z(Zᵀ(M₀ + θΔM)Z)⁻¹Zᵀ dθ`（j = 0・1）を、束 (ZᵀΔMZ, ZᵀM₀Z) の固有値で、厳密に。"""
    A0 = (Z.T * m0[None, :]) @ Z
    dA = (Z.T * (m1 - m0)[None, :]) @ Z
    lam, V = eigh(dA, A0)                                                  # dA V = A0 V Λ、VᵀA0V = I。λ > −1
    small = np.abs(lam) < 1e-6
    ls = np.where(small, 1.0, lam)
    f0 = np.where(small, 1.0 - lam / 2 + lam * lam / 3, np.log1p(ls) / ls)
    f1 = np.where(small, 0.5 - lam / 3 + lam * lam / 4, (ls - np.log1p(ls)) / (ls * ls))
    ZV = Z @ V
    return (ZV * f0[None, :]) @ ZV.T, (ZV * f1[None, :]) @ ZV.T


def rel(x, y):
    return float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))


def tied_run(A, mu, ths):
    """結ばれた組（#518 の 129.3 節と同じ：質量 1・入る A・出る 0 の制御体積と、質量 μ・入る μ/4・出る μ/4 の制御体積が、1 つの自由度 y に結ばれる。
    y₀ = 0・c̄ = 1）。形 Pπ の小区間（端 ths）。返す：(渡す値の差〔形 − 厳密〕, 終わりの値の差)。"""
    m = np.array([1.0, mu])
    F = np.array([A, mu / 4])
    O = np.array([0.0, mu / 4])
    M0, Fi, Oo = m.sum(), F.sum(), O.sum()
    ae, be = Fi / M0, Oo / M0
    vex = 1.0 - float(w_fun(ae, be))
    yex = -math.expm1((Fi / (Fi - Oo)) * math.log(M0 / (M0 + Fi - Oo)))
    y, tot = 0.0, 0.0
    for j in range(len(ths) - 1):
        w = ths[j + 1] - ths[j]
        mj = m + ths[j] * (F - O)
        a, b = F * w / mj, O * w / mj
        den = float((mj * a / (1.0 - w_fun(a, b))).sum())
        v = y + (1.0 - y) * (Fi * w) / den
        y = (mj.sum() * y + Fi * w - Oo * w * v) / (mj.sum() + (Fi - Oo) * w)
        tot += w * v
    return tot - vex, y - yex


# ---------------------------------------------------------------- (II) 帯の模型
def band_step_parts(B, k):
    P = p128()
    return P.P127.Step(B, k)


def band_pi(B, k, ths):
    """帯の模型の形 Pπ（小区間の端 ths）。返す：T（u₁ = T u₀）。`482_128` の `Sub.p_pi` の、等分でない版。"""
    P = p128()
    st = band_step_parts(B, k)
    Z, R, nz = st.Z, st.R, 4 * st.n
    Uu, Uc = np.eye(nz), np.zeros((nz, nz))
    Au, Ac = np.zeros((nz, nz)), np.zeros((nz, nz))
    for j in range(len(ths) - 1):
        w = ths[j + 1] - ths[j]
        mj, mn = st.m0 + ths[j] * (st.m1 - st.m0), st.m0 + ths[j + 1] * (st.m1 - st.m0)
        Fin, F = st.Fin * w, st.F * w
        W, _W2, X = P.coef(mj, mn, Fin, F)
        K = (Z.T / X[None, :]) @ Z
        Yu = np.linalg.solve(K, Z.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, Z.T * ((1.0 - W) / X)[None, :])
        Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)
        Au += Vu * w
        Ac += Vc * w
        Pj = Z @ np.linalg.solve((Z.T * mn[None, :]) @ Z, Z.T)
        Uu, Uc = (Pj @ (mj[:, None] * Uu - F[:, None] * Vu), Pj @ (mj[:, None] * Uc + np.diag(Fin) - F[:, None] * Vc))
    Cm = R @ np.linalg.solve(np.eye(nz) - Ac @ R, Au)
    return Uu + Uc @ Cm


def band_b(B, k, delta=None):
    """帯の模型の案 B。delta = None：厳密な `𝒫̄`。delta：案 A の切り方の上の、中点の求積。返す：T。"""
    st = band_step_parts(B, k)
    Z, nz = st.Z, 4 * st.n
    if delta is None:
        P0, P1 = pencil_moments(Z, st.m0, st.m1)
    else:
        ths = partition(st.m0, st.m1, delta)
        P0, P1 = np.zeros((nz, nz)), np.zeros((nz, nz))
        for j in range(len(ths) - 1):
            w, tm = ths[j + 1] - ths[j], 0.5 * (ths[j] + ths[j + 1])
            m = st.m0 + tm * (st.m1 - st.m0)
            Pm = Z @ np.linalg.solve((Z.T * m[None, :]) @ Z, Z.T)
            P0 += w * Pm
            P1 += w * tm * Pm
    V = np.linalg.solve(np.eye(nz) + P1 @ st.GF, P0 * st.m0[None, :])       # ⟨u⟩ = V u₀
    return Z @ np.linalg.solve((Z.T * st.m1[None, :]) @ Z, Z.T @ (np.diag(st.m0) - st.GF @ V))


def band_umap(B, k, form, par=None):
    P = p128()
    if form == "P":
        return P.P127.Step(B, k).parts("P")["T"]
    if form == "U":                                                        # 等分
        return band_pi(B, k, uniform(par))
    if form == "A":                                                        # 案 A
        st = band_step_parts(B, k)
        return band_pi(B, k, partition(st.m0, st.m1, par))
    if form == "B":
        return band_b(B, k, par)
    if form == "Rbad":
        return P.P127.Step(B, k).parts("Rbad")["T"]
    raise ValueError(form)


def band_gmap(B, k, form, par=None):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * band_umap(B, k, form, par) / s0[None, :]


_BCACHE = {}


def band_get(ratio, C, n=32, m=4):
    key = (ratio, C, n, m)
    if key not in _BCACHE:
        _BCACHE[key] = p128().P125.get(n, ratio, m, C)
    return _BCACHE[key]


def band_march(ratio, C, ic, form, par=None):
    B = band_get(ratio, C)
    g = np.sqrt(B.mass(0)) * B.x0(ic)
    n0 = float(np.linalg.norm(g))
    for k in range(B.nc):
        g = band_gmap(B, k, form, par) @ g
    return B.Sb @ g / n0


def band_mid(B, k, ths, theta):
    """案 C：帯の模型の中点則（`BandF.step` の "A1m"・拘束つき・粘性 0）を、小区間（端 ths）ごとに。g の上の写像を返す。小区間 1 個なら、`BandF.step` と同じ。"""
    Z, nz = B.Z, 4 * B.n
    m0, m1 = B.mass(k), B.mass(k + 1)
    L = B.Lfull(k, theta)                                                  # 流束について 1 次：小区間の分は、幅を掛ける
    G, I = np.eye(nz), np.eye(nz)
    for j in range(len(ths) - 1):
        w = ths[j + 1] - ths[j]
        sa, sb = np.sqrt(m0 + ths[j] * (m1 - m0)), np.sqrt(m0 + ths[j + 1] * (m1 - m0))
        S = 0.5 * (sa + sb)
        My = 2.0 * (Z.T * (S * S)[None, :]) @ Z - Z.T @ (w * L) @ Z
        Y = np.linalg.solve(My, 2.0 * Z.T * S[None, :])
        pr = (sb[:, None] * Z) @ np.linalg.solve((Z.T * (sb * sb)[None, :]) @ Z, Z.T * sb[None, :])
        G = pr @ (2.0 * (S[:, None] * Z) @ Y - I) @ G
    return G


def band_d(B, k, ths, theta):
    """案 D：圧力を消した式を、小区間（端 ths）ごとに、厳密な `𝒫̄` で。返す：T（u₁ = T u₀）。運ぶ行列は `L + ½ diag(M₁ − M₀)`（提供側の核を使わない）。"""
    Z, nz = B.Z, 4 * B.n
    m0, m1 = B.mass(k), B.mass(k + 1)
    Tm = B.Lfull(k, theta) + 0.5 * np.diag(m1 - m0)
    Q, I = np.diag(m0), np.eye(nz)
    for j in range(len(ths) - 1):
        w = ths[j + 1] - ths[j]
        P0, P1 = pencil_moments(Z, m0 + ths[j] * (m1 - m0), m0 + ths[j + 1] * (m1 - m0))
        V = np.linalg.solve(I - P1 @ (w * Tm), P0 @ Q)
        Q = Q + (w * Tm) @ V
    return Z @ np.linalg.solve((Z.T * m1[None, :]) @ Z, Z.T @ Q)


def d_gmap(B, k, ths, theta):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * band_d(B, k, ths, theta) / s0[None, :]


def d_march(ratio, C, ic, theta, form, par):
    B = band_get(ratio, C)
    g = np.sqrt(B.mass(0)) * B.x0(ic)
    n0 = float(np.linalg.norm(g))
    for k in range(B.nc):
        g = d_gmap(B, k, mid_ths(B, k, form, par), theta) @ g
    return B.Sb @ g / n0


def d_norm(ratio, C, theta, form, par):
    B = band_get(ratio, C)
    return max(float(np.linalg.norm(d_gmap(B, k, mid_ths(B, k, form, par), theta), 2)) for k in range(B.nc))


def mid_ths(B, k, form, par):
    if form == "U":
        return uniform(par)
    return partition(B.mass(k), B.mass(k + 1), par)


def mid_march(ratio, C, ic, theta, form, par):
    B = band_get(ratio, C)
    g = np.sqrt(B.mass(0)) * B.x0(ic)
    n0 = float(np.linalg.norm(g))
    for k in range(B.nc):
        g = band_mid(B, k, mid_ths(B, k, form, par), theta) @ g
    return B.Sb @ g / n0


def mid_norm(ratio, C, theta, form, par):
    B = band_get(ratio, C)
    return max(float(np.linalg.norm(band_mid(B, k, mid_ths(B, k, form, par), theta), 2)) for k in range(B.nc))


def band_count(ratio, C, delta):
    """案 A の小区間の数：(1 ステップあたりの平均, 最大)。"""
    B = band_get(ratio, C)
    qs = [len(partition(B.mass(k), B.mass(k + 1), delta)) - 1 for k in range(B.nc)]
    return float(np.mean(qs)), int(max(qs))


def band_norm(ratio, C, form, par=None):
    B = band_get(ratio, C)
    return max(float(np.linalg.norm(band_gmap(B, k, form, par), 2)) for k in range(B.nc))


CS = (0.25, 0.125, 0.0625, 0.03125)

TOOLS = {
    "K1": {"長さ": "該当しない：未知数 8 の系の 1 ステップ（`solve_ivp`・相対 1e-11）"},
    "K2": {"長さ": "該当しない：行列の恒等式"},
    "K3": {"長さ": "該当しない：1 ステップの式（Gauss の求積）"},
    "K4": {"長さ": "該当しない：自由度 1 の閉じた式（1 ステップ・小区間 1・16・256）"},
    "K5": {"長さ": "該当しない：未知数 8 の系の 1 ステップ（小区間 4096 まで）"},
    "K6": {"長さ": "N = 32、密度比 100（写像）・1e3（比）、C = 1/4〜1/32、1 セル"},
    "K7": {"長さ": "N = 32、密度比 100（写像）・1e3（比）、C = 1/4〜1/32、1 セル"},
    "K8": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ（写像）"},
    "S0 感度": {"長さ": "該当しない：未知数 8 の系の 1 ステップ"},
    "S1 感度": {"長さ": "該当しない：自由度 1 の閉じた式"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "該当しない：自由度 1 の閉じた式（印字だけ）"},
}

TI = "流束を止めた 1 ステップの、物理の型の小さい拘束つきの系（制御体積 8・拘束 3。入る値は与えた定数）"
TII = "帯の並進の模型（拘束つき・提供側。形 Pπ の小区間を、等分でなく切った形）"
TIII = "帯の並進の模型（拘束つき・両側の平均。等式の形の中点則を、等分でない小区間ごとに当てた形）"

PRED = {
    "P1（176.1・176.2 節：証明）圧力を消した式 (E1) と、低階の分け (E2) は、恒等式": {
        "線": "物理の型の小さい系（A = 2.5・250・2.5e4 × 乱数の組 6 つ）：(E1) の差 ÷ 大きさ（θ = 0.2・0.6・1）≤ 1e-5、(E2) の差 ÷ 大きさ（θ = 0.2・0.6・1）≤ 1e-8",
        "見積もり": "(E1)：`d(Mu)/dθ = Tu − Dᵀπ` に Zᵀ を掛けて 0 から θ まで積分（補題 133-1 と同じ証明）。(E2)：Woodbury の式。数の差は、`solve_ivp` の許容（相対 1e-11）と、質量の比（A = 2.5e4 で 1e5）の丸めだけ",
        "感度": "S0 感度",
        "時刻": "該当しない：1 ステップの中の時刻 θ",
        "退化": "無い",
        "床": "該当しない：恒等式の残差",
        "型": [TI],
        "固定": {"系": "制御体積 8・拘束 3", "C": "1/4"},
        "軸": {"A": [2.5, 250.0, 2.5e4]},
        "最小": {TI: "該当しない：数え上げ・見積もりではなく、恒等式（証明）"},
        "参照": "無い：等式の両辺の差（時刻ごとに解いた解は、左辺を作る為だけに使う：その許容は道具の行 K1・K5 で見る）",
        "切り方": "無い：全ての成分で読む（切らない）",
    },
    "P2（176.4 節：補題 128-1 の証明は、小区間の幅に依らない）案 A（等分でない小区間の形 Pπ）の 1 ステップは、質量のノルムを増やさない": {
        "線": "帯の模型（N = 32）・密度比 10・1e3・1e6 × C = 1/4・1/16 × δ = 1・1/2、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下",
        "見積もり": "補題 128-1 と同じ収支：小区間ごとに、圧力の仕事は 0（`v_j ∈ Z`・`π_j ⊥ Z`）、終わりの射影は直交、入る値はステップ全体の（幅の重みの）時間平均で、Jensen は幅の重みでも成り立つ",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TII],
        "固定": {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）", "格子": "N = 32", "波数": "m = 4", "帯の位置": "a = 0", "運ぶ値": "提供側"},
        "軸": {"密度比": [10.0, 1e6], "δ": [0.5, 1.0]},
        "最小": {TII: "該当しない：見積もりではなく、補題（収支の式）"},
        "参照": "無い：ノルムそのもの（参照の解を使わない）",
        "切り方": "無い：全ての成分の 2 ノルム",
    },
    "P3（段 2。176.6 節：定理 172-1 の (4) を小区間ごとに）案 C（等式の形の中点則を、等分でない小区間ごとに。拘束つき・終わりに射影）の 1 ステップは、質量のノルムを増やさない": {
        "線": "帯の模型（N = 32）・両側の平均・密度比 10・1e3・1e6 × C = 1/4・1/16 × δ = 1・1/2、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下",
        "見積もり": "小区間ごとに：`ū ∈ ker D` で圧力の仕事は 0、運ぶ項の 2 次形式は 0（両側の平均：歪対称）で `‖ĝ‖ = ‖g‖`（定理 172-1 の (4)・補題 119-1）、終わりの射影は g の上で直交。積も 1 以下",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：定理の等式・不等式の確かめ",
        "型": [TIII],
        "固定": {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）", "格子": "N = 32", "波数": "m = 4", "帯の位置": "a = 0", "運ぶ値": "両側の平均（θ = 0）", "粘性": "0"},
        "軸": {"密度比": [10.0, 1e6], "δ": [0.5, 1.0]},
        "最小": {TIII: "該当しない：見積もりではなく、定理（等式）"},
        "参照": "無い：ノルムそのもの（参照の解を使わない）",
        "切り方": "無い：全ての成分の 2 ノルム",
    },
}


def e1_e2(A, seed, ths=(0.2, 0.6, 1.0), bad=None):
    """(E1) と (E2) の差 ÷ 大きさ の最大。bad = 'p0'：(E1) の 𝒫(θ) を 𝒫(0) に。bad = 'noK'：(E2) の K を落とす。"""
    S = Phys(A, seed)
    _ub, _u1, dn = S.resolved(dense=ths)
    e1 = 0.0
    for th in ths:
        u, U = dn[th]
        Q = S.m0 * S.u0 + S.Fin * S.c * th - S.Fout * U
        Pm = S.P(0.0 if bad == "p0" else th)
        e1 = max(e1, rel(Pm @ Q, u))
    idx = [0, 1]
    E = np.zeros((S.n, 2))
    E[0, 0] = E[1, 1] = 1.0
    dM = (S.m1 - S.m0)[idx]
    Pr = S.P(1.0)
    K = E.T @ Pr @ E
    e2 = 0.0
    for th in ths:
        if th == 1.0:
            rhs = Pr
        else:
            core = np.diag(1.0 / ((th - 1.0) * dM)) + (0.0 if bad == "noK" else 1.0) * K
            rhs = Pr - Pr @ E @ np.linalg.solve(core, E.T @ Pr)
        e2 = max(e2, rel(rhs, S.P(th)))
    return e1, e2


def e3_res(A, seed):
    """(E3) の左辺 − 右辺 ÷ E₀（案 B・厳密な `𝒫̄`）。"""
    S = Phys(A, seed)
    ubar, u1 = S.form_b()
    Q0 = S.m0 * S.u0
    dQ = S.Fin * S.c - S.Fout * ubar
    E0, E1 = 0.5 * float(S.u0 @ (S.m0 * S.u0)), 0.5 * float(u1 @ (S.m1 * u1))
    gq, wq = np.polynomial.legendre.leggauss(12)
    ths = partition(S.m0, S.m1, 0.1)
    integ = 0.0
    for j in range(len(ths) - 1):
        for x, w in zip(gq, wq):
            th = 0.5 * (ths[j] + ths[j + 1]) + 0.5 * (ths[j + 1] - ths[j]) * x
            u = S.P(th) @ (Q0 + th * dQ)
            integ += 0.5 * (ths[j + 1] - ths[j]) * w * float(u @ ((S.m1 - S.m0) * u))
    return abs((E1 - E0) - (float(dQ @ ubar) - 0.5 * integ)) / E0


def tools():
    ok = {}
    a = max(e1_e2(25.0, s, ths=(0.3, 1.0))[0] for s in range(3))
    b1 = min(e1_e2(25.0, s, ths=(0.3, 1.0), bad="p0")[0] for s in range(3))
    ok["K1"] = a <= 1e-6
    print("(K1) (E1)：差 ÷ 大きさ の最大 %.1e  %s" % (a, "当たり" if ok["K1"] else "外れ"))
    a = max(e1_e2(25.0, s, ths=(0.37, 1.0))[1] for s in range(3))
    b2 = min(e1_e2(25.0, s, ths=(0.37,), bad="noK")[1] for s in range(3))
    ok["K2"] = a <= 1e-9
    print("(K2) (E2)：差 ÷ 大きさ の最大 %.1e  %s" % (a, "当たり" if ok["K2"] else "外れ"))
    ok["S0 感度"] = b1 >= 1e-3 and b2 >= 1e-3
    print("(S0 感度) 既知の違反：(E1) の 𝒫(θ) を 𝒫(0) に：差の最小 %.1e。(E2) の K を落とす：差の最小 %.1e  %s" % (b1, b2, "当たり" if ok["S0 感度"] else "外れ"))
    a = max(e3_res(A, s) for A in (2.5, 250.0) for s in range(3))
    ok["K3"] = a <= 1e-8
    print("(K3) (E3)：左辺 − 右辺 ÷ E₀ の最大 %.1e  %s" % (a, "当たり" if ok["K3"] else "外れ"))
    rec = {1: 9.234e-03, 16: 1.299e-03, 256: 4.891e-06}
    got = {q: tied_run(250.0, 1.0, uniform(q))[0] for q in rec}
    a = max(abs(got[q] / rec[q] - 1.0) for q in rec)
    ok["K4"] = a <= 2e-3
    print("(K4) 結ばれた組（A = 250・μ = 1）の等分の小区間 q = 1・16・256 の渡す値の差：%s（記録との相対の差の最大 %.1e）  %s" % (
        "・".join("%.3e" % got[q] for q in rec), a, "当たり" if ok["K4"] else "外れ"))
    S = Phys(250.0, 1)
    ub1, _ = S.p_pi(uniform(1))
    Z, W = S.Z, w_fun(S.Fin / S.m0, S.Fout / S.m0)
    X = (1.0 - W) / S.Fin
    fp = Z @ np.linalg.solve((Z.T / X[None, :]) @ Z, Z.T @ ((W * S.u0 + (1.0 - W) * S.c) / X))
    a = rel(ub1, fp)
    S2 = Phys(2.5, 1)
    ex, u1x, _ = S2.resolved()
    bq = rel(S2.p_pi(uniform(4096))[0], ex)
    nq = 4000
    Zs, nz = S2.Z, S2.Z.shape[1]

    def f(th, y):
        m = S2.mass(th)
        return np.linalg.solve((Zs.T * m[None, :]) @ Zs, Zs.T @ (S2.Fin * (S2.c - Zs @ y)))

    y = np.linalg.lstsq(Zs, S2.u0, rcond=None)[0]
    h = 1.0 / nq
    for k in range(nq):
        th = k * h
        k1 = f(th, y)
        k2 = f(th + h / 2, y + h / 2 * k1)
        k3 = f(th + h / 2, y + h / 2 * k2)
        k4 = f(th + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    cq = rel(Zs @ y, u1x)
    ok["K5"] = a <= 1e-12 and bq <= 1e-4 and cq <= 1e-7
    print("(K5) 小さい系：小区間 1 個 − 形 P %.1e、A = 2.5 の等分 4096 個 − 時刻ごとに解いた解 %.1e、`solve_ivp` − RK4（終わりの値）%.1e  %s" % (
        a, bq, cq, "当たり" if ok["K5"] else "外れ"))
    P = p128()
    B = band_get(100.0, 0.25)
    a = max(rel(band_pi(B, k, uniform(4)), P.Sub(B, k, 4).p_pi()) for k in range(B.nc))
    xs = [band_march(1e3, C, "L", "P") for C in CS]
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
    r1, r2 = d[0] / d[1], d[1] / d[2]
    ok["K6"] = a <= 1e-10 and abs(r1 - 3.14) <= 0.02 and abs(r2 - 2.44) <= 0.02
    print("(K6) 帯の模型：等分 4 個の写像 − `Sub.p_pi` %.1e、形 P の比（密度比 1e3・L）%.2f・%.2f（記録 3.14・2.44）  %s" % (a, r1, r2, "当たり" if ok["K6"] else "外れ"))
    B = band_get(100.0, 0.25)
    a = max(rel(band_mid(B, k, uniform(1), th), B.step(k, th, "A1m", True)) for k in range(B.nc) for th in (0.0, 1.0))
    xs = [mid_march(1e3, C, "L", 0.0, "U", 1) for C in CS]
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
    r1, r2 = d[0] / d[1], d[1] / d[2]
    ok["K7"] = a <= 1e-10 and abs(r1 - 1.04) <= 0.02 and abs(r2 - 0.98) <= 0.02
    print("(K7) 帯の模型の中点則：小区間 1 個の写像 − `BandF.step` %.1e、両側の平均の比（密度比 1e3・L）%.2f・%.2f（記録 1.04・0.98）  %s" % (a, r1, r2, "当たり" if ok["K7"] else "外れ"))
    B = band_get(100.0, 0.25)
    a = max(rel(B.Lfull(k, 1.0) + 0.5 * np.diag(B.mass(k + 1) - B.mass(k)), -band_step_parts(B, k).GF) for k in range(B.nc))
    b = max(rel(band_d(B, k, uniform(1), 1.0), band_b(B, k, None)) for k in range(B.nc))
    ok["K8"] = a <= 1e-10 and b <= 1e-9
    print("(K8) 案 D の作り：提供側の `L + ½ΔM` − (−G_F) %.1e、小区間 1 個・提供側の案 D − 案 B %.1e  %s" % (a, b, "当たり" if ok["K8"] else "外れ"))
    a = tied_run(250.0, 1.0, uniform(8))[0] / tied_run(250.0, 1.0, uniform(16))[0]
    ok["S1 感度"] = a >= 1.1
    print("(S1 感度) 結ばれた組：等分 q = 8 と 16 の差の比 %.2f  %s" % (a, "当たり" if ok["S1 感度"] else "外れ"))
    a = band_norm(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = a >= 1e-3
    print("(S2 感度) 帯の模型：質量を入れない射影の 1 ステップのノルム − 1 = %+.3e  %s" % (a, "当たり" if ok["S2 感度"] else "外れ"))
    print("(M0) 結ばれた組（A = 250・μ = 1）：案 A の切り方 δ｜小区間の数｜渡す値の差")
    m0, m1 = np.array([1.0, 1.0]), np.array([251.0, 1.0])
    for dl in (1.0, 0.5, 0.25):
        ths = partition(m0, m1, dl)
        print("    δ = %-5g｜%3d｜%+.3e（同じ数の等分：%+.3e）" % (dl, len(ths) - 1, tied_run(250.0, 1.0, ths)[0], tied_run(250.0, 1.0, uniform(len(ths) - 1))[0]))
    ok["M0"] = True
    return ok


def main():
    keys = list(PRED)
    res = {}
    w1, w2 = 0.0, 0.0
    for A in (2.5, 250.0, 2.5e4):
        e = [e1_e2(A, s) for s in range(6)]
        a1, a2 = max(x[0] for x in e), max(x[1] for x in e)
        w1, w2 = max(w1, a1), max(w2, a2)
        print("    A = %-8g：(E1) の差 ÷ 大きさ の最大 %.1e、(E2) %.1e" % (A, a1, a2), flush=True)
    res[keys[0]] = bool(w1 <= 1e-5 and w2 <= 1e-8)
    print("P1：(E1) ≤ 1e-5・(E2) ≤ 1e-8  %s" % ("当たり" if res[keys[0]] else "外れ"))
    P = p128()
    bad, worst = 0, -1.0
    for ratio in (10.0, 1e3, 1e6):
        for C in (0.25, 0.0625):
            for dl in (1.0, 0.5):
                v = band_norm(ratio, C, "A", dl) - 1.0
                line = P.tol(ratio)
                worst = max(worst, v / line)
                bad += int(v > line)
                print("    密度比 %-6g C = %-7g δ = %-4g：ノルム − 1 = %+.2e（線 %.1e）｜小区間の数 平均 %.2f・最大 %d" % ((ratio, C, dl, v, line) + band_count(ratio, C, dl)), flush=True)
    res[keys[1]] = bad == 0
    print("P2：案 A のノルム − 1 が線以下（線に対する比の最大 %.2e）  %s" % (worst, "当たり" if bad == 0 else "外れ"))
    bad, worst = 0, -1.0
    for ratio in (10.0, 1e3, 1e6):
        for C in (0.25, 0.0625):
            for dl in (1.0, 0.5):
                v = mid_norm(ratio, C, 0.0, "A", dl) - 1.0
                line = P.tol(ratio)
                worst = max(worst, v / line)
                bad += int(v > line)
                print("    密度比 %-6g C = %-7g δ = %-4g：案 C（両側の平均）のノルム − 1 = %+.2e（線 %.1e）" % (ratio, C, dl, v, line), flush=True)
    res[keys[2]] = bad == 0
    print("P3：案 C のノルム − 1 が線以下（線に対する比の最大 %.2e）  %s" % (worst, "当たり" if bad == 0 else "外れ"))
    return res


def measure_tied():
    """測るだけ（176.5 節。打ち切りの条件 (ア)）：結ばれた組の、渡す値の差（形 − 厳密）。案 A（δ）と、同じ数の等分。A = 250・2500・2.5e5、μ = 1・1e3。"""
    for A, mu in ((250.0, 1.0), (2500.0, 1.0), (2.5e5, 1.0), (250.0, 1e3), (2.5e5, 1e3)):
        m0, m1 = np.array([1.0, mu]), np.array([1.0 + A, mu])
        print("A = %g・μ = %g｜形 P（小区間 1）：%+.3e" % (A, mu, tied_run(A, mu, uniform(1))[0]))
        for dl in (1.0, 0.5, 0.25, 0.125):
            ths = partition(m0, m1, dl)
            q = len(ths) - 1
            d, e = tied_run(A, mu, ths)
            du, eu = tied_run(A, mu, uniform(q))
            print("    δ = %-6g｜小区間 %3d｜案 A：渡す値 %+.3e・終わりの値 %+.2e｜等分：%+.3e・%+.2e｜等分 ÷ 案 A %.3g" % (dl, q, d, e, du, eu, du / d), flush=True)


def measure_phys():
    """測るだけ（176.5 節。打ち切りの条件 (エ)）：物理の型の小さい系（乱数の組 6 つの最大）の、渡す値の誤差（最大のノルム ÷ 渡す値の最大）と、終わりの値の誤差
    （終わりの質量の重みの 2 ノルム ÷ 同じノルムの大きさ）。形 P／等分 8・64／案 A（δ = 1・1/2・1/4）／案 B（厳密な 𝒫̄）／案 B（δ = 1/2・1/4 の切り方の中点の求積）。"""
    for A in (2.5, 25.0, 250.0, 2500.0, 2.5e4):
        rows = {}
        for s in range(6):
            S = Phys(A, s)
            ex, u1, _ = S.resolved()

            def errs(pair):
                ub, ue = pair
                wn = np.sqrt(S.m1)
                return rel(ub, ex), float(np.linalg.norm(wn * (ue - u1)) / np.linalg.norm(wn * u1))

            cand = {"形 P": S.p_pi(uniform(1)), "等分 8": S.p_pi(uniform(8)), "等分 64": S.p_pi(uniform(64))}
            for dl in (1.0, 0.5, 0.25):
                ths = partition(S.m0, S.m1, dl)
                cand["案 A δ=%g（%d）" % (dl, len(ths) - 1)] = S.p_pi(ths)
            cand["案 B 厳密"] = S.form_b()
            for dl in (0.5, 0.25):
                ths = partition(S.m0, S.m1, dl)
                cand["案 B 求積 δ=%g（%d）" % (dl, len(ths) - 1)] = S.form_b(ths)
            for k, v in cand.items():
                e = errs(v)
                rows[k] = (max(rows.get(k, (0, 0))[0], e[0]), max(rows.get(k, (0, 0))[1], e[1]))
        print("A = %g（密度比 %g）" % (A, A / CQ))
        for k, (a, b) in rows.items():
            print("    %-22s｜渡す値 %.3e｜終わりの値 %.3e" % (k, a, b), flush=True)


def _band_rows(ratio, ic, forms, ref):
    xr = [band_march(ratio, C, ic, *ref) for C in CS]
    for nm, fm in forms:
        xs = [band_march(ratio, C, ic, *fm) for C in CS]
        d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
        dr = [float(np.linalg.norm(xs[j] - xr[j])) for j in range(4)]
        print("    %-16s｜比 %.2f・%.2f｜逐次の差 %s｜参照との差 %s" % (
            nm, d[0] / d[1], d[1] / d[2], "・".join("%.3e" % x for x in d), "・".join("%.2e" % x for x in dr)), flush=True)


def measure_band():
    """測るだけ（176.5 節。打ち切りの条件 (イ)）：帯の模型（N = 32・a = 0・帯が 1 セル進んだ時刻）の、逐次の差の比（C = 1/4 → 1/32）と、参照（等分 128 個の形 Pπ）との差。
    密度比 1e3・1e4、擾乱 L・S。形 P／等分 8・16／案 A（δ = 1・1/2・1/4）／案 B（厳密な 𝒫̄）。案 A の小区間の数（平均・最大）も。"""
    forms = [("形 P", ("P",)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5)), ("案 A δ=1/4", ("A", 0.25)), ("案 B 厳密", ("B", None))]
    for ratio in (1e3, 1e4):
        for dl in (1.0, 0.5, 0.25):
            print("密度比 %g・δ = %g：小区間の数（平均・最大）%s" % (ratio, dl, "｜".join("C=1/%d：%.2f・%d" % ((round(1 / C),) + band_count(ratio, C, dl)) for C in CS)))
        for ic in ("L", "S"):
            print("密度比 %g・擾乱 %s（参照：等分 128）" % (ratio, ic))
            _band_rows(ratio, ic, forms, ("U", 128))


def measure_bandn():
    """測るだけ（176.5 節。打ち切りの条件 (オ)）：帯の模型の、案 B（厳密な 𝒫̄）の 1 ステップのノルム − 1（g の上の写像の 2 ノルム。全てのステップの最大）。密度比 10〜1e6、C = 1/4・1/16。
    並べる物：形 P、案 A（δ = 1/2）。丸めの線は `max(1e-9, 100 × 密度比 × 4n × ε)`。"""
    P = p128()
    for ratio in (10.0, 1e2, 1e3, 1e4, 1e6):
        for C in (0.25, 0.0625):
            print("密度比 %-6g C = %-7g｜線 %.1e｜形 P %+.2e｜案 A（δ = 1/2）%+.2e｜案 B（厳密）%+.3e" % (
                ratio, C, P.tol(ratio), band_norm(ratio, C, "P") - 1.0, band_norm(ratio, C, "A", 0.5) - 1.0, band_norm(ratio, C, "B", None) - 1.0), flush=True)


def measure_bandc():
    """測るだけ（176.6 節。打ち切りの条件 (カ)(キ)）：帯の模型の、案 C（等式の形の中点則を、案 A の切り方の小区間ごとに）。逐次の差の比（C = 1/4 → 1/32）と、参照（等分 128 個の小区間の、同じ中点則）との差。
    運ぶ値：両側の平均（θ = 0）と、提供側（θ = 1：対照）。密度比 1e3・1e4、擾乱 L・S。並べる物：小区間なし／等分 8・16／案 C（δ = 1・1/2・1/4）。"""
    forms = [("小区間なし", ("U", 1)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("案 C δ=1", ("A", 1.0)), ("案 C δ=1/2", ("A", 0.5)), ("案 C δ=1/4", ("A", 0.25))]
    for ratio in (1e3, 1e4):
        for theta, tn in ((0.0, "両側の平均"), (1.0, "提供側")):
            for ic in ("L", "S"):
                print("密度比 %g・%s・擾乱 %s（参照：等分 128 の中点則）" % (ratio, tn, ic))
                xr = [mid_march(ratio, C, ic, theta, "U", 128) for C in CS]
                for nm, fm in forms:
                    xs = [mid_march(ratio, C, ic, theta, *fm) for C in CS]
                    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
                    dr = [float(np.linalg.norm(xs[j] - xr[j])) for j in range(4)]
                    print("    %-14s｜比 %.2f・%.2f｜逐次の差 %s｜参照との差 %s" % (
                        nm, d[0] / d[1], d[1] / d[2], "・".join("%.3e" % x for x in d), "・".join("%.2e" % x for x in dr)), flush=True)


def measure_bandd():
    """測るだけ（176.7 節。打ち切りの条件 (ク)(ケ)(コ)）：帯の模型の、案 D（圧力を消した式を、案 A の切り方の小区間ごとに、厳密な 𝒫̄ で）。逐次の差の比（C = 1/4 → 1/32）と、
    参照（等分 128 個の案 D）との差、参照と「等分 128 個の中点則（案 C の参照）」の差（同じ式の、別の離散化どうしの照らし）、1 ステップのノルム − 1（δ = 1/2。C = 1/4・1/16）。
    運ぶ値：両側の平均（θ = 0）と、提供側（θ = 1）。密度比 1e3・1e4、擾乱 L・S。並べる物：小区間なし／等分 8・16／案 D（δ = 1・1/2・1/4）。"""
    P = p128()
    forms = [("小区間なし", ("U", 1)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("案 D δ=1", ("A", 1.0)), ("案 D δ=1/2", ("A", 0.5)), ("案 D δ=1/4", ("A", 0.25))]
    for ratio in (1e3, 1e4):
        for theta, tn in ((0.0, "両側の平均"), (1.0, "提供側")):
            print("密度比 %g・%s：案 D（δ = 1/2）のノルム − 1：C = 1/4 %+.2e・C = 1/16 %+.2e（線 %.1e）｜小区間なし：%+.2e・%+.2e" % (
                ratio, tn, d_norm(ratio, 0.25, theta, "A", 0.5) - 1.0, d_norm(ratio, 0.0625, theta, "A", 0.5) - 1.0, P.tol(ratio),
                d_norm(ratio, 0.25, theta, "U", 1) - 1.0, d_norm(ratio, 0.0625, theta, "U", 1) - 1.0), flush=True)
            for ic in ("L", "S"):
                xr = [d_march(ratio, C, ic, theta, "U", 128) for C in CS]
                xm = [mid_march(ratio, C, ic, theta, "U", 128) for C in CS]
                print("密度比 %g・%s・擾乱 %s（参照：等分 128 の案 D。等分 128 の中点則との差：%s）" % (
                    ratio, tn, ic, "・".join("%.2e" % float(np.linalg.norm(xr[j] - xm[j])) for j in range(4))))
                for nm, fm in forms:
                    xs = [d_march(ratio, C, ic, theta, *fm) for C in CS]
                    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
                    dr = [float(np.linalg.norm(xs[j] - xr[j])) for j in range(4)]
                    print("    %-14s｜比 %.2f・%.2f｜逐次の差 %s｜参照との差 %s" % (
                        nm, d[0] / d[1], d[1] / d[2], "・".join("%.3e" % x for x in d), "・".join("%.2e" % x for x in dr)), flush=True)


def measure_eig():
    """測るだけ（176.8 節。仮説 H-osc の読み方は、台本の頭に固定）：帯の模型の、流束を止めた 1 ステップ（k = 0）の、拘束つきの式 `𝓜(θ) y′ = Zᵀ(T − ΔM)Z y` の固有値 λ
    （1 ステップを単位。θ = 0：ステップの始めの質量）。`T = L + ½ΔM`（L：`BandF.Lfull`）。運ぶ値：両側の平均（θ_c = 0）と、提供側（θ_c = 1）。密度比 1e2・1e3・1e4、C = 1/4・1/16。
    印字：`max|Im λ|`、`(C/2)√密度比` との比、`min Re λ`（最も速く減る成分）、`max Re λ`。"""
    for ratio in (1e2, 1e3, 1e4):
        for C in (0.25, 0.0625):
            B = band_get(ratio, C)
            Z = B.Z
            m0, m1 = B.mass(0), B.mass(1)
            Mz = (Z.T * m0[None, :]) @ Z
            ref = 0.5 * C * math.sqrt(ratio)
            row = []
            for th, nm in ((0.0, "両側の平均"), (1.0, "提供側")):
                Gm = np.linalg.solve(Mz, Z.T @ (B.Lfull(0, th) - 0.5 * np.diag(m1 - m0)) @ Z)
                lam = np.linalg.eigvals(Gm)
                row.append("%s：max|Im λ| %.3e（÷ (C/2)√密度比 = %.2f）・min Re λ %+.3e・max Re λ %+.2e" % (
                    nm, float(np.abs(lam.imag).max()), float(np.abs(lam.imag).max()) / ref, float(lam.real.min()), float(lam.real.max())))
            print("密度比 %-6g C = %-7g（(C/2)√密度比 = %.3g、C × 密度比 = %g）｜%s" % (ratio, C, ref, C * ratio, "｜".join(row)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"tied": measure_tied, "phys": measure_phys, "band": measure_band, "bandn": measure_bandn, "bandc": measure_bandc, "bandd": measure_bandd,
                          "eig": measure_eig}, PRED, TOOLS, __file__)
