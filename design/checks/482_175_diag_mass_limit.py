"""#482 順 175（B の 7665875284。ユーザーの指示その 112 の条件つきの承認。行：G6・G2・G7 の前提）：道 (ヲ)＝層の模型で、対角の物理の質量のまま、接線の向きで 3 次以上が在るか・無いか。と、ユーザーの恒等式（非対角・非可換の質量でのエネルギーの式）の検算。
`design/482_175_diag_mass_limit.md`。門つき（`_template.entry12`）。
**方式（同一性）**：ここで流すのは、(1) 区分的に一定の密度と、区分的に滑らかな関数の、**求積の式どうしの比べ**（定理 175-1 の証明が使う、端の項の係数の確かめ）、(2) 乱数の対称正定値の行列の代数（恒等式の検算）だけ。
  **離散の方式・射影・流れの解き手・CCD・CCD から導いた作用素は、何も流さない。** 定理 175-1 は式の証明で、台本が確かめるのは、その中の 2 つの係数と、恒等式。
置き方
  周期 [0, 1)、ρ ＝ r（`x_I ≤ x < x_J`）・1（ほか）、格子の節点 `x_g = g/N`。
  (あ) 界面の位置を節点に足した時（相ごとの圧力のセル）：節点の山形の核 `κ̂_g` の重み `r̂_g = ∫ρκ̂_g`（＝ 台形則）。`T(U) = Σ_g r̂_g U(x_g) − ∫ρU`。U：連続・界面で折れる（順 174 の製造解と同じ形）。
      導出の式（175.2 節）：`T ≈ Σ_界面 (h²/12)[ρ_左 U′(x_I⁻) − ρ_右 U′(x_I⁺)]`。
  (い) 界面を節点に足さない時・点の値の読み：`r_g = ∫_{x_g − h/2}^{x_g + h/2} ρ`、`T_pt(U) = Σ_g r_g U(x_g) − ∫ρU`、U：滑らか。
      導出の式（順 173 の命題 173-3 の係数）：`T_pt ≈ Σ_界面 (ρ_右 − ρ_左) h² U′(x_I) [1/24 − θ(1 − θ)/2]`（θ：界面を含む区間の中の、界面の左の割合）。
      **C の独立の計算（#482 7665286566）は、`1/24` の項が出ない、としている：どちらが合うかを、この行で決める。**
**打ち切りの条件と、結論の当て方（流す前に固定）**
  (ア) P1（(あ) の係数）が外れたら：定理 175-1 の端の項の係数が誤り。定理の「2 次の項が残る」の主張は、係数を直すまで出さない。
  (イ) P2（(い) の係数）が外れたら：順 173 の命題 173-3 の係数の D の式が誤り（C の式を、並べて測る）。定理 175-1 には使っていない。
  (ウ) P3（恒等式）が外れたら：ユーザーの恒等式の、D の検算（手の計算）が誤り。
道具の行（`--tools`）
  (K1) 求積の確かめ：`∫ρU`（相ごと・セルごとの Gauss 12 点）を、N = 64 と 128 で比べて、差 ≤ 1e-12 × 値。
  (K2) 一様な密度（r = 1）・滑らかな U の既知の答え：(あ) の T は、節点を足さなければ 1e-13 以下（周期の台形則）。
  (K3) 既知の答え：対角（可換）の `M₀`・`M₁` では、`A = (√M₀ + √M₁)/2`、恒等式 `ΔE = ūᵀΔq − ½ūᵀΔM ū` は定理 172-1 の式（残差 ≤ 1e-12）。
  (S1 感度) (あ) の物差しが、端の項を見る：r = 1e3 で、`|T| ÷ (h² × 最大の ρ|U′|)` が 1e-3 を超える（0 ではない）。
  (S2 感度) 恒等式の物差しが、対称な部分の食い違いを見る：`N_s` の対称な部分を 1% ずらすと、1 ステップのエネルギーの相対の変化 > 1e-6。
見込み：下の PRED。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.linalg import sqrtm  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

TWO_PI = 2.0 * math.pi
XI0, XJ0 = 0.3137, 0.7071
GQ, WQ = np.polynomial.legendre.leggauss(12)


def heavy(x):
    x = np.asarray(x, float) % 1.0
    return (XI0 <= x) & (x < XJ0)


def Ukink(x, hv):
    """連続・周期・界面で折れる U と U′（順 174 の製造解と同じ形）。hv：その点を、帯の中の側として読むか。x ∈ [0, 1)。"""
    x = np.asarray(x, float)
    Lin = XJ0 - XI0
    cout = -Lin / (1.0 - Lin)
    xo = np.where(x >= XJ0 - 1e-15, x - XJ0, x + 1.0 - XJ0)
    K = np.where(hv, x - XI0, Lin + cout * xo)
    dK = np.where(hv, 1.0, cout) * np.ones_like(x)
    g, dg = 1.0 + 0.5 * np.cos(TWO_PI * x), -0.5 * TWO_PI * np.sin(TWO_PI * x)
    return np.sin(TWO_PI * x + 0.4) + 0.3 * K * g, TWO_PI * np.cos(TWO_PI * x + 0.4) + 0.3 * (dK * g + K * dg)


def Usmooth(x, hv=None):
    x = np.asarray(x, float)
    return np.sin(TWO_PI * x + 0.4), TWO_PI * np.cos(TWO_PI * x + 0.4)


def nodes(N, fitted):
    x = list(np.arange(N) / N)
    if fitted:
        x += [t for t in (XI0, XJ0) if min(abs(t - np.arange(N) / N)) > 1e-14]
    return np.array(sorted(x))


def integral(N, r, U):
    """`∫ρU`：界面と格子の節点で切った区分ごとの Gauss 12 点。"""
    xs = nodes(N, True)
    tot = 0.0
    for c in range(len(xs)):
        xl, xr = xs[c], (xs[c + 1] if c < len(xs) - 1 else 1.0)
        hv = bool(heavy(0.5 * (xl + xr)))
        xq = 0.5 * (xl + xr) + 0.5 * (xr - xl) * GQ
        tot += (r if hv else 1.0) * float((0.5 * (xr - xl) * WQ * U(xq, np.full(len(xq), hv))[0]).sum())
    return tot


def trap_fitted(N, r, U, fitted=True):
    """(あ) `T = Σ r̂_g U(x_g) − ∫ρU`（r̂ ＝ 山形の核の重み ＝ 台形則）。返す：(T, 導出の式の値)。"""
    xs = nodes(N, fitted)
    n = len(xs)
    h = 1.0 / N
    s = 0.0
    for g in range(n):
        xl = xs[g - 1] if g > 0 else xs[-1] - 1.0
        xr = xs[g + 1] if g < n - 1 else xs[0] + 1.0
        rl = r if bool(heavy(0.5 * (xl + xs[g]))) else 1.0
        rr = r if bool(heavy(0.5 * (xs[g] + xr))) else 1.0
        ug = float(U(np.array([xs[g]]), heavy(np.array([xs[g]])))[0][0])
        s += 0.5 * (rl * (xs[g] - xl) + rr * (xr - xs[g])) * ug
    T = s - integral(N, r, U)
    f = 0.0
    for xc, rl, rr, hl, hr in ((XI0, 1.0, r, False, True), (XJ0, r, 1.0, True, False)):
        dl = float(U(np.array([xc]), np.array([hl]))[1][0])
        dr = float(U(np.array([xc]), np.array([hr]))[1][0])
        f += h * h / 12.0 * (rl * dl - rr * dr)
    return T, f


def trap_point(N, r):
    """(い) `T_pt = Σ r_g U(x_g) − ∫ρU`（r_g ＝ 節点を中心にした区間の質量。U は滑らか）。返す：(T_pt, D の式, C の式〔1/24 の項なし〕, 界面ごとの θ)。"""
    h = 1.0 / N
    xg = np.arange(N) * h
    prim = lambda x: x + (r - 1.0) * np.clip(x - XI0, 0.0, XJ0 - XI0)          # noqa: E731
    rg = prim(xg + 0.5 * h) - prim(xg - 0.5 * h)
    rg[0] = prim(0.5 * h) - prim(0.0) + prim(1.0) - prim(1.0 - 0.5 * h)
    T = float((rg * Usmooth(xg)[0]).sum()) - integral(N, r, Usmooth)
    fD, fC, ths = 0.0, 0.0, []
    for xc, rl, rr in ((XI0, 1.0, r), (XJ0, r, 1.0)):
        g = math.floor(xc / h + 0.5)
        th = (xc - (g * h - 0.5 * h)) / h
        ths.append(th)
        d = float(Usmooth(np.array([xc]))[1][0])
        fD += (rr - rl) * h * h * d * (1.0 / 24.0 - th * (1.0 - th) / 2.0)
        fC += (rr - rl) * h * h * d * (-th * (1.0 - th) / 2.0)
    return T, fD, fC, ths


def spd(rng, n, spread=3.0):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q * np.exp(rng.uniform(0.0, spread, n))) @ Q.T


def identity_res(rng, n=12, diag=False):
    """ユーザーの恒等式の 3 本の残差（相対）：`Δq − (AΔg + ΔS ḡ)`、`ΔS A + AΔS − ΔM`、`ΔE − (ūᵀΔq − ½ūᵀΔMū)`。"""
    if diag:
        M0, M1 = np.diag(np.exp(rng.uniform(0, 3, n))), np.diag(np.exp(rng.uniform(0, 3, n)))
    else:
        M0, M1 = spd(rng, n), spd(rng, n)
    S0, S1 = np.real(sqrtm(M0)), np.real(sqrtm(M1))
    u0, u1 = rng.standard_normal(n), rng.standard_normal(n)
    g0, g1 = S0 @ u0, S1 @ u1
    A, gb = 0.5 * (S0 + S1), 0.5 * (g0 + g1)
    ub = np.linalg.solve(A, gb)
    dq, dS, dM = M1 @ u1 - M0 @ u0, S1 - S0, M1 - M0
    r1 = np.abs(dq - (A @ (g1 - g0) + dS @ gb)).max() / np.abs(dq).max()
    r2 = np.abs(dS @ A + A @ dS - dM).max() / np.abs(dM).max()
    dE = 0.5 * (g1 @ g1 - g0 @ g0)
    r3 = abs(dE - (ub @ dq - 0.5 * ub @ dM @ ub)) / (0.5 * (g1 @ g1 + g0 @ g0))
    comm = float(np.abs(M0 @ M1 - M1 @ M0).max() / np.abs(M0 @ M1).max())
    return float(r1), float(r2), float(r3), comm


def step_energy(rng, n=12, npr=4, dt=0.1, eps=0.0):
    """1 ステップ：`Δq = −Δt N_s ū − Δt Dᵀp`、`Dū = 0`、`sym(N_s) = −ΔM/(2Δt)`（+ eps × 対称な乱数）。返す：エネルギーの相対の変化、拘束の残差。"""
    M0 = spd(rng, n)
    M1 = M0 + 0.2 * spd(rng, n, 1.0) * rng.choice([-1.0, 1.0]) * 0.1
    M1 = 0.5 * (M1 + M1.T)
    assert np.linalg.eigvalsh(M1).min() > 0
    S0, S1 = np.real(sqrtm(M0)), np.real(sqrtm(M1))
    A = 0.5 * (S0 + S1)
    Ai = np.linalg.inv(A)
    K = rng.standard_normal((n, n))
    sym = -(M1 - M0) / (2.0 * dt)
    if eps:
        P = rng.standard_normal((n, n))
        sym = sym + eps * np.abs(sym).max() * 0.5 * (P + P.T)
    Ns = sym + 0.5 * (K - K.T)
    D = rng.standard_normal((npr, n))
    g0 = rng.standard_normal(n)
    # 未知：g1, p。 A(g1 − g0) + ΔS ḡ = −Δt N_s A⁻¹ ḡ − Δt Dᵀ p、 D A⁻¹ ḡ = 0
    L = A + 0.5 * (S1 - S0) + 0.5 * dt * Ns @ Ai
    R = A - 0.5 * (S1 - S0) - 0.5 * dt * Ns @ Ai
    Kmat = np.block([[L, dt * D.T], [D @ Ai, np.zeros((npr, npr))]])
    sol = np.linalg.solve(Kmat, np.concatenate((R @ g0, -D @ Ai @ g0)))
    g1 = sol[:n]
    return abs(g1 @ g1 - g0 @ g0) / (g0 @ g0), float(np.abs(D @ Ai @ (0.5 * (g0 + g1))).max())


TOOLS = {
    "K1": {"長さ": "該当しない：Gauss 12 点の求積（N = 64・128）"},
    "K2": {"長さ": "該当しない：N = 64"},
    "K3": {"長さ": "該当しない：乱数 50 組"},
    "S1 感度": {"長さ": "該当しない：N = 128"},
    "S2 感度": {"長さ": "該当しない：乱数 20 組・1 ステップ"},
}

TA = "区分的に一定の密度（界面 2 つ・周期）の、台形の型の求積の誤差（界面の位置を節点に足した時。連続で折れる U）"
TB = "同、界面を節点に足さない時・点の値の読み（滑らかな U）"
TC = "対称正定値の行列（非対角・非可換）の代数"

PRED = {
    "P1（175.2 節：導出。定理 175-1 が使う係数）(あ) の `T ÷ 式` は 1 に寄る：端の項は `(h²/12)[ρ_左 U′(x_I⁻) − ρ_右 U′(x_I⁺)]`": {
        "線": "r = 10・1e3・1e-3 × N = 256・512：`T ÷ 式` ∈ [0.9, 1.1]",
        "見積もり": "175.2 節：相ごとの台形則の、Euler–Maclaurin の端の項。次の項は h³（比で h の程度）。最小の組（N = 32・64、r = 10・1e3・1e-3）の比は、N = 32 で 0.908・0.924・1.063、N = 64 で 0.978・0.983・1.030",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの時刻の求積",
        "退化": "式の値の絶対値が 1e-12 以下の組は、読めない",
        "床": 1e4,
        "型": [TA],
        "固定": {"界面": "0.3137・0.7071", "U": "sin(2πx + 0.4) + 0.3K(x)(1 + 0.5cos 2πx)"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [256, 512]},
        "最小": {TA: {"組": "この台本の `trap_fitted` を、N = 32 と 64・r = 10 と 1e3 と 1e-3 で、見込みの固定の前に流した（値・式は N = 64・r = 1e3）", "値": 1.1395e-01, "式": 1.1588e-01, "軸の値": {"比": [10, 1e3, 1e-3], "格子": [32, 64]}}},
        "参照": "無い：比べる相手は、閉じた式の U と、区分ごとの Gauss の求積（K1 で確かめる）。収束させた助変数は、使わない",
        "切り方": "無い：周期の全体の和",
    },
    "P2（順 173 の命題 173-3 の係数：D の導出）(い) の `T_pt ÷ D の式` は 1 に寄る：`(ρ_右 − ρ_左) h² U′(x_I) [1/24 − θ(1 − θ)/2]`（C の式〔1/24 の項なし〕ではない）": {
        "線": "r = 10・1e3・1e-3 × N = 256・512：`T_pt ÷ D の式` ∈ [0.9, 1.1]",
        "見積もり": "中点則の Euler–Maclaurin の端の項（1/24）と、界面を含む区間の 1 次のモーメント。最小の組（N = 32・64。3 つの比で同じ）の比は 1.037・0.970（C の式との比は 0.657・0.626）",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの時刻の求積",
        "退化": "D の式の値の絶対値が、`h²` の 1e-4 倍以下（2 つの界面の寄与が打ち消す・角かっこが 0 に近い）の組は、読めない",
        "床": 1e4,
        "型": [TB],
        "固定": {"界面": "0.3137・0.7071", "U": "sin(2πx + 0.4)"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [256, 512]},
        "最小": {TB: {"組": "この台本の `trap_point` を、N = 32 と 64・r = 10 と 1e3 と 1e-3 で、見込みの固定の前に流した（値・式は N = 64・r = 1e3）", "値": 9.5561e-02, "式": 9.8547e-02, "軸の値": {"比": [10, 1e3, 1e-3], "格子": [32, 64]}}},
        "参照": "無い：比べる相手は、閉じた式の U と、区分ごとの Gauss の求積",
        "切り方": "無い：周期の全体の和",
    },
    "P3（175.4 節：検算＝証明）ユーザーの恒等式 3 本は、対称正定値で非可換の `M₀`・`M₁` で成り立ち、`sym(N_s) = −ΔM/(2Δt)`・`Dū = 0` の 1 ステップは、エネルギーを保つ": {
        "線": "乱数 50 組（n = 12、固有値の比 e³、交換子は 0 でない）：恒等式の 3 本の相対の残差 ≤ 1e-10。乱数 20 組の 1 ステップ：エネルギーの相対の変化 ≤ 1e-10",
        "見積もり": "175.4 節：積の差の式と、`ΔS A + AΔS = S₁² − S₀²`、2 次形式は対称な部分だけ",
        "感度": "S2 感度",
        "時刻": "1 ステップ",
        "退化": "無い",
        "床": 1e4,
        "型": [TC],
        "固定": {"大きさ": "n = 12、拘束 4 本", "Δt": "0.1"},
        "軸": {"乱数の組": [0, 49]},
        "最小": {TC: "該当しない：数え上げ・見積もりではなく、恒等式（証明）"},
        "参照": "無い：等式の残差（参照の解を使わない）",
        "切り方": "無い：行列・ベクトルの全ての成分で読む（切らない）",
    },
}


def tools():
    ok = {}
    w = max(abs(integral(64, r, Ukink) - integral(128, r, Ukink)) / abs(integral(128, r, Ukink)) for r in (10.0, 1e3, 1e-3))
    ok["K1"] = w <= 1e-12
    print("(K1) `∫ρU` の、N = 64 と 128 の求積の相対の差の最大 %.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    T = trap_fitted(64, 1.0, Usmooth, fitted=False)[0]
    ok["K2"] = abs(T) <= 1e-13
    print("(K2) 一様な密度・滑らかな U・節点を足さない：T = %.1e  %s" % (T, "当たり" if ok["K2"] else "外れ"))
    rng = np.random.default_rng(2)
    w = max(max(identity_res(rng, diag=True)[:3]) for _ in range(50))
    ok["K3"] = w <= 1e-12
    print("(K3) 対角の質量での、恒等式 3 本の相対の残差の最大（乱数 50 組）%.1e  %s" % (w, "当たり" if ok["K3"] else "外れ"))
    T, f = trap_fitted(128, 1e3, Ukink)
    v = abs(T) / ((1.0 / 128) ** 2 * 1e3 * 8.0)
    ok["S1 感度"] = v > 1e-3
    print("(S1 感度) r = 1e3・N = 128：`|T| ÷ (h² × 1e3 × 8)` = %.3e（0 ではない）  %s" % (v, "当たり" if ok["S1 感度"] else "外れ"))
    rng = np.random.default_rng(6)
    s = min(step_energy(rng, eps=0.01)[0] for _ in range(20))
    ok["S2 感度"] = s > 1e-6
    print("(S2 感度) `N_s` の対称な部分を 1%% ずらした時の、エネルギーの相対の変化の最小（20 組）%.1e  %s" % (s, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    rat, readable = [], True
    for r in (10.0, 1e3, 1e-3):
        for N in (256, 512):
            T, f = trap_fitted(N, r, Ukink)
            if abs(f) <= 1e-12:
                readable = False
                continue
            rat.append(T / f)
            print("    (あ) r = %-6g N = %d：T = %+.6e、式 %+.6e、比 %.4f" % (r, N, T, f, rat[-1]), flush=True)
    res[keys[0]] = bool(readable and all(0.9 <= x <= 1.1 for x in rat))
    print("P1：`T ÷ 式` %.4f〜%.4f  %s" % (min(rat), max(rat), "当たり" if res[keys[0]] else "外れ"))
    ratD, ratC, readable = [], [], True
    for r in (10.0, 1e3, 1e-3):
        for N in (256, 512):
            T, fD, fC, ths = trap_point(N, r)
            if abs(fD) <= 1e-4 / N ** 2:
                readable = False
                print("    (い) r = %-6g N = %d：D の式の値 %.2e：読めない" % (r, N, fD))
                continue
            ratD.append(T / fD)
            ratC.append(T / fC)
            print("    (い) r = %-6g N = %d（θ = %.3f・%.3f）：T_pt = %+.6e、D の式 %+.6e（比 %.4f）、C の式 %+.6e（比 %.4f）" % (r, N, ths[0], ths[1], T, fD, ratD[-1], fC, ratC[-1]), flush=True)
    res[keys[1]] = bool(readable and ratD and all(0.9 <= x <= 1.1 for x in ratD))
    print("P2：`T_pt ÷ D の式` %s｜`÷ C の式` %s%s  %s" % ("・".join("%.4f" % x for x in ratD), "・".join("%.4f" % x for x in ratC), "" if readable else "（読めない組が在る）", "当たり" if res[keys[1]] else "外れ"))
    rng = np.random.default_rng(13)
    V = np.array([identity_res(rng) for _ in range(50)])
    en = [step_energy(rng) for _ in range(20)]
    w3, we, wc = float(V[:, :3].max()), max(e[0] for e in en), max(e[1] for e in en)
    res[keys[2]] = bool(w3 <= 1e-10 and we <= 1e-10)
    print("P3：恒等式 3 本の相対の残差の最大 %.1e・%.1e・%.1e（交換子の相対の大きさ 最小 %.2f）。1 ステップのエネルギーの相対の変化の最大 %.1e（拘束の残差 %.1e）  %s" % (
        V[:, 0].max(), V[:, 1].max(), V[:, 2].max(), V[:, 3].min(), we, wc, "当たり" if res[keys[2]] else "外れ"))
    return res


if __name__ == "__main__":
    entry12(tools, main, {}, PRED, TOOLS, __file__)
