"""#482 順 174（B の 7665405233。ユーザーの指示その 111 の条件つきの承認。行：G6・G2・G7 の前提）：接線の向きを含む層の模型（静止・線形・固定の格子）で、正の物理の質量・保存・随伴・高次を満たす構成が在るか。`design/482_174_layer_galerkin.md`。門つき（`_template.entry12`）。
**方式（同一性）**：ここで流すのは、**層の模型の射影の、流れ関数の形の Galerkin 法**（1 次元・周期・界面 2 つの、小さい行列の代数）。法線の流束 U を、節点（格子の面 + 界面の位置）の値から、**相ごとの局所の多項式の補間**（s 点・次数 s − 1。界面の節点は両方の相が共有）で再構築し、
  接線の速度を `V = −U′/k`（セルの中で、発散が厳密に 0）と置く。質量は、再構築した場の運動エネルギーの Gram 行列（`∫ρ(UW + U′W′/k²)`：対称・正定値）。
  **再構築は、局所の多項式の補間で、CCD ではない・CCD から導いた作用素でもない**（CCD の `(f, f′, f″)` からの Hermite の補間の代わり）。主張するのは、再構築の中身に依らない部分（厳密に発散 0 の適合する空間・質量の内積での直交の射影・誤差 ＝ 最良の近似）と、この補間での次数・一様さの数。流れの解き手・試作・時間発展は、流さない。
置き方（174.2 節）：ρ ＝ r（`x_I ≤ x < x_J`）・1（ほか）。与える場 `(U*, V*)`、厳密な射影 `(U, V = −U′/k)`、`U* = U + βP′`、`V* = V − kβP`（P：連続・周期）。離散：`a(U_h, φ) = ∫ρ[U*φ − V*φ′/k]`、`a(U, W) = ∫ρ(UW + U′W′/k²)`。
  界面の節点が格子の節点に近い時（間隔 ÷ h < 1/4）は、2 つの節点の値の代わりに、値と「差 ÷ 間隔 × h」を未知数に取る（同じ空間。行列の条件を保つ為）。
**打ち切りの条件と、結論の当て方（流す前に固定）**
  (ア) P1（Galerkin の誤差 ≤ 補間の誤差）が外れたら：台本か構成の誤り。結論は出さない。
  (イ) P2（エネルギーのノルムの次数）が外れたら：この構成では「高次」を言わない。
  (ウ) P3（界面の位置への一様さ）が外れたら：この構成では「切られたセルの大きさに依らない定数」を言わない（B の (b) に当たる側の材料）。
  3 本とも当たり：「層の模型では、対称・正の（Gram の）質量・厳密な発散 0・随伴・高次の構成が在る」と言う。**対角の質量（定理 172-1 の文字どおりの前提）での成立は、この台本では言わない。**
道具の行（`--tools`）
  (K1) 厳密解の確かめ：弱い形の残差 `a(U, φ) − ℓ(φ)` が、U に厳密解（求積）を入れた時、試験関数（節点の基底の全て）で ≤ 1e-9 × ノルム（N = 16、s = 6、r = 1e3）。
  (K2) 一様な密度（r = 1）・界面の節点なしの既知の答え：s = 4 のエネルギーの誤差の比（N = 16 → 32）が 6〜10（3 次）、s = 6 が 24〜40（5 次）。
  (K3) 適合：再構築した `U_h` の、節点での跳び ≤ 1e-10（面の流束が 1 つ。`V_h = −U_h′/k` で、発散は作りで厳密に 0）。エネルギー：`‖u_h‖_ρ ≤ ‖u*‖_ρ`（射影）。
  (K4) 未知数の取り替え（値と差）の既知の答え：θ = 0.3（取り替えなし）と θ = 0.2（取り替えあり）の近くで、同じ問題の誤差が連続（θ = 0.2499 と 0.2501 の誤差の差 ≤ 1%）。
  (S1 感度) 物差しが、界面の節点を入れない形（またぐ補間）を見る：r = 1e3・N = 32・s = 6 で、エネルギーの誤差が、入れた形の 100 倍を超える。
見込み：下の PRED。測るだけの行：`norms`（相ごと・場所ごとの最大の誤差と傾き）、`cond`（行列の条件数と θ）、`ratio`（密度比を振った時の、軽い相の誤差）、`swapoff`（θ の端で、未知数の取り替えを切った時の誤差：C の 7665690751 の文 4 への足し。見込みなし）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

TWO_PI = 2.0 * math.pi
XI0, XJ0, KW = 0.3137, 0.7071, 3.0


class Prob:
    """厳密解と与える場。`U = sin(2πx + 0.4) + 0.3 K(x)(1 + 0.5 cos 2πx)`（K：連続・周期・界面で折れる区分的な 1 次式）、`P = p₀ cos(2πx + 1)`。"""

    def __init__(self, xI, xJ, r, k=KW):
        self.xI, self.xJ, self.r, self.k = xI, xJ, r, k
        self.Lin = xJ - xI
        self.cout = -self.Lin / (1.0 - self.Lin)
        self.p0 = 2.0 * r / (1.0 + r)

    def heavy(self, x):
        return (self.xI <= (x % 1.0)) & ((x % 1.0) < self.xJ)

    def rho(self, x):
        return np.where(self.heavy(x), self.r, 1.0)

    def K(self, x, hv):
        """K と K′。hv：その点を、重い相の側として読むか（界面の上の片側の値の為）。x ∈ [0, 1)。"""
        x = np.asarray(x, float)
        kin = x - self.xI
        xo = np.where(x >= self.xJ - 1e-15, x - self.xJ, x + 1.0 - self.xJ)
        kout = self.Lin + self.cout * xo
        return np.where(hv, kin, kout), np.where(hv, 1.0, self.cout) * np.ones_like(x)

    def U(self, x, hv):
        K, dK = self.K(x, hv)
        g, dg = 1.0 + 0.5 * np.cos(TWO_PI * x), -0.5 * TWO_PI * np.sin(TWO_PI * x)
        return np.sin(TWO_PI * x + 0.4) + 0.3 * K * g, TWO_PI * np.cos(TWO_PI * x + 0.4) + 0.3 * (dK * g + K * dg)

    def star(self, x, hv):
        """(U*, V*)。"""
        U, dU = self.U(x, hv)
        beta = np.where(hv, 1.0 / self.r, 1.0)
        P, dP = self.p0 * np.cos(TWO_PI * x + 1.0), -self.p0 * TWO_PI * np.sin(TWO_PI * x + 1.0)
        return U + beta * dP, -dU / self.k - self.k * beta * P


def mesh(N, pr, fitted=True):
    """節点（周期）。fitted：界面の位置を節点に足す。返す：節点の位置（昇順）、界面の節点の番号（無ければ空）。"""
    x = np.arange(N) / N
    if not fitted:
        return x, []
    xs = list(x)
    for t in (pr.xI, pr.xJ):
        if min(abs(t - x)) > 1e-14:
            xs.append(t)
    xs = np.array(sorted(xs))
    return xs, [int(np.argmin(np.abs(xs - t))) for t in (pr.xI, pr.xJ)]


def lagrange(xn, xq):
    """節点 xn（s 個）の Lagrange の基底の、点 xq での値と 1 階（積の形：近い節点でも、項ごとの相対の精度を保つ）。"""
    s = len(xn)
    L = np.ones((len(xq), s))
    dL = np.zeros((len(xq), s))
    for m in range(s):
        den = 1.0
        for j in range(s):
            if j != m:
                den *= (xn[m] - xn[j])
        for j in range(s):
            if j == m:
                continue
            L[:, m] *= (xq - xn[j])
            term = np.ones(len(xq))
            for i in range(s):
                if i != m and i != j:
                    term *= (xq - xn[i])
            dL[:, m] += term
        L[:, m] /= den
        dL[:, m] /= den
    return L, dL


def assemble(N, pr, s, fitted=True, swap=True):
    """Galerkin の行列・右辺と、後で誤差を測る為の、セルごとの表。未知数：節点の値（swap の対では、値と、差 ÷ 間隔 × h）。"""
    xs, iface = mesh(N, pr, fitted)
    n = len(xs)
    h = 1.0 / N
    gq, wq = np.polynomial.legendre.leggauss(s + 3)
    C = {i: [(i, 1.0)] for i in range(n)}
    for I in iface if swap else []:
        gl = (xs[I] - xs[(I - 1) % n]) % 1.0
        gr = (xs[(I + 1) % n] - xs[I]) % 1.0
        nb, gap = ((I - 1) % n, gl) if gl <= gr else ((I + 1) % n, gr)
        if gap / h < 0.25:
            C[I] = [(nb, 1.0), (I, gap / h)]            # U_I = U_nb + (gap/h) b。b を、番号 I の未知数に置く
    arcs = {}
    if iface:
        I, J = iface
        ih = list(range(I, J + 1))
        il = list(range(J, n)) + list(range(0, I + 1))
        arcs[True] = (ih, np.array([xs[i] for i in ih]))
        arcs[False] = (il, np.array([xs[i] for i in range(J, n)] + [xs[i] + 1.0 for i in range(0, I + 1)]))
        assert len(ih) >= s and len(il) >= s, "相の中の節点が s 個に足りない"
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    cells = []
    for c in range(n):
        xl = xs[c]
        xr = xs[c + 1] if c < n - 1 else xs[0] + 1.0
        hv = bool(pr.heavy(np.array([0.5 * (xl + xr)]))[0])
        if iface:
            idx, px = arcs[hv]
            a0 = idx.index(c) if not (hv is False and c == n - 1) else idx.index(n - 1)
            st = min(max(a0 - (s // 2 - 1), 0), len(idx) - s)
            ids = idx[st:st + s]
            xn = px[st:st + s]
            shift = px[a0] - xl
        else:
            ids = [(c - (s // 2 - 1) + j) % n for j in range(s)]
            xn = np.array([xl + (j - (s // 2 - 1)) * h for j in range(s)])
            shift = 0.0
        xq = 0.5 * (xl + xr) + 0.5 * (xr - xl) * gq
        w = 0.5 * (xr - xl) * wq
        L, dL = lagrange(xn, xq + shift)
        Le, _ = lagrange(xn, np.array([xl, xr]) + shift)
        cols = {}
        for m, g in enumerate(ids):
            for (dof, cf) in C[g]:
                if dof not in cols:
                    cols[dof] = [np.zeros(len(xq)), np.zeros(len(xq)), np.zeros(2)]
                cols[dof][0] += cf * L[:, m]
                cols[dof][1] += cf * dL[:, m]
                cols[dof][2] += cf * Le[:, m]
        dofs = list(cols)
        B = np.array([cols[d][0] for d in dofs]).T
        dB = np.array([cols[d][1] for d in dofs]).T
        Be = np.array([cols[d][2] for d in dofs]).T
        if fitted:
            hvq = np.full(len(xq), hv)
        else:
            hvq = pr.heavy(xq)
        rq = np.where(hvq, pr.r, 1.0)
        Us, Vs = pr.star(xq % 1.0, hvq)
        A[np.ix_(dofs, dofs)] += B.T @ ((w * rq)[:, None] * B) + dB.T @ ((w * rq)[:, None] * dB) / pr.k ** 2
        rhs[dofs] += B.T @ (w * rq * Us) - dB.T @ (w * rq * Vs) / pr.k
        cells.append((dofs, B, dB, xq, w, rq, hvq, xl, xr, Be))
    return {"A": A, "rhs": rhs, "cells": cells, "xs": xs, "C": C, "iface": iface, "h": h, "n": n}


def nodal_exact(S, pr):
    """厳密解の節点の値を、未知数（取り替えの後）に直した物。"""
    xs, n = S["xs"], S["n"]
    U = np.array([float(pr.U(np.array([x]), pr.heavy(np.array([x])))[0][0]) for x in xs])
    out = U.copy()
    for I, lst in S["C"].items():
        if len(lst) == 2:
            nb, cf = lst[0][0], lst[1][1]
            out[I] = (U[I] - U[nb]) / cf
    return out


def err(S, pr, coef):
    """(エネルギーのノルムの誤差, 表：相・場所ごとの |U − U_h|・|V − V_h| の最大)。場所：'near'（界面から 3h 以内）・'far'（1/8 より遠い）。"""
    e2 = 0.0
    tab = {}
    for dofs, B, dB, xq, w, rq, hvq, xl, xr, Be in S["cells"]:
        U, dU = pr.U(xq % 1.0, hvq)
        eu = U - B @ coef[dofs]
        ev = (dU - dB @ coef[dofs]) / pr.k
        e2 += float((w * rq * (eu ** 2 + ev ** 2)).sum())
        xm = (0.5 * (xl + xr)) % 1.0
        d = min(abs(((xm - t + 0.5) % 1.0) - 0.5) for t in (pr.xI, pr.xJ))
        reg = "near" if d <= 3.0 * S["h"] else ("far" if d > 0.125 else "mid")
        ph = "重" if bool(hvq[len(hvq) // 2]) else "軽"
        for nm, v in (("U", eu), ("V", ev)):
            key = (ph, reg, nm)
            tab[key] = max(tab.get(key, 0.0), float(np.abs(v).max()))
    return math.sqrt(e2), tab


def run(N, xI, xJ, r, s, fitted=True, swap=True):
    pr = Prob(xI, xJ, r)
    S = assemble(N, pr, s, fitted, swap)
    coef = np.linalg.solve(S["A"], S["rhs"])
    eg, tab = err(S, pr, coef)
    ei, _ = err(S, pr, nodal_exact(S, pr))
    return eg, ei, tab, S, coef, pr


TOOLS = {
    "K1": {"長さ": "該当しない：N = 16 の密な行列"},
    "K2": {"長さ": "該当しない：N = 16・32"},
    "K3": {"長さ": "該当しない：N = 16"},
    "K4": {"長さ": "該当しない：N = 32、θ = 0.2499・0.2501"},
    "S1 感度": {"長さ": "該当しない：N = 32"},
}

TY = "層の模型（静止・線形・周期・界面 2 つ）の射影の、流れ関数の形の Galerkin 法（相ごとの補間・界面の節点つき）"
THS = [1e-6, 1e-3, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0 - 1e-3, 1.0 - 1e-6]


def xI_theta(N, th):
    h = 1.0 / N
    return (math.floor(XI0 / h) + th) * h


PRED = {
    "P1（174.2 節：証明）Galerkin の解の、質量の内積（ρ の重みの L2）での速度の誤差は、同じ空間の中の補間の誤差を超えない（直交の射影 ＝ 最良の近似。定数 1）": {
        "線": "s = 4・6 × r = 10・1e3・1e-3 × N = 16・32・64・128（界面 0.3137・0.7071）と、θ の走査（P3 の組）：`Galerkin の誤差 ÷ 補間の誤差 ≤ 1 + 1e-6` が全て",
        "見積もり": "174.2 節：`a(U − U_h, W) = 0`（Galerkin の直交）と、エネルギーのノルム ＝ 速度の、ρ の重みの L2 のノルム",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "補間の誤差が 1e-11 以下の組は、読めない（丸め）",
        "床": 1e3,
        "型": [TY],
        "固定": {"波数": "k = 3", "界面": "0.3137・0.7071（走査では、I を格子の節点から θh に）", "再構築": "相ごとの s 点の多項式の補間（CCD ではない）"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [16, 32, 64, 128], "点の数 s": [4, 6]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：比べる相手は、閉じた式の厳密解（製造解）。収束させた助変数は、使わない",
        "切り方": "無い：領域の全体のノルム",
    },
    "P2（174.2 節：導出）エネルギーのノルムの誤差は、h の s − 1 次（接線の速度 ＝ 再構築の 1 階の次数）": {
        "線": "r = 10・1e3・1e-3：N = 32 → 128 の平均の傾き `log2(E₃₂/E₁₂₈)/2` が、s = 4 で 2.5 以上、s = 6 で 4.5 以上",
        "見積もり": "174.2 節：相ごとに滑らかな解の、s 点の補間の 1 階の誤差は `h^{s−1}`。界面は節点なので、折れは補間の妨げにならない。最小の組（N = 16 → 24、r = 1e3・10・1e-3）の傾きは、s = 4 で 2.13・2.23・2.93、s = 6 で 2.94・3.12・4.73：粗い格子では s − 1 に届かず、界面の位相（N ごとに変わる）で揺れる。線は、N = 32 以上の、2 段の平均で置く",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "誤差が 1e-11 以下の組は、読めない",
        "床": 1e3,
        "型": [TY],
        "固定": {"波数": "k = 3", "界面": "0.3137・0.7071"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [32, 128], "点の数 s": [4, 6]},
        "最小": {TY: {"組": "この台本の `run(N, …)` を、N = 16 と 24・s = 4 と 6・r = 1e3 と 10 と 1e-3 で、見込みの固定の前に流した（値・式は、s = 6・r = 1e3 の傾きと、見積もりの s − 1）", "値": 2.94, "式": 5.0,
                      "軸の値": {"比": [10, 1e3, 1e-3], "格子": [16, 24], "点の数 s": [4, 6]}}},
        "参照": "無い：比べる相手は、閉じた式の厳密解（製造解）",
        "切り方": "無い：領域の全体のノルム",
    },
    "P3（174.2 節：証明 + 見積もり）誤差の定数は、界面の節点の、格子の節点からの距離 θh に依らずに有界（θ → 0・1 を含む）": {
        "線": "N = 32、s = 6、r = 1e3・1e-3、θ = 1e-6・1e-3・0.05・0.2・0.5・0.8・0.95・1 − 1e-3・1 − 1e-6：エネルギーの誤差の最大 ÷ θ = 0.5 の値 ≤ 3",
        "見積もり": "P1（定数 1）と、補間の誤差が、節点の近さで悪くならない事（近い 2 点を含む補間の誤差は、節点の多項式の積で抑えられる）。最小の組（θ = 0.05・0.5・0.95、r = 1e3・1e-3）の比は 1.09・1.22",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": {"格子": "N = 32", "点の数": "s = 6", "界面 J": "0.7071"},
        "軸": {"比": [1e3, 1e-3], "割合 θ": [1e-6, 0.5, 1.0 - 1e-6]},
        "最小": {TY: {"組": "この台本の `run(32, xI_theta(32, θ), …)` を、θ = 0.05・0.5・0.95、r = 1e3 と 1e-3 で、見込みの固定の前に流した（値は、最大 ÷ θ = 0.5 の値、式は線の 3）", "値": 1.215, "式": 3.0,
                      "軸の値": {"比": [1e3, 1e-3], "割合 θ": [0.05, 0.5, 0.95]}}},
        "参照": "無い：比べる相手は、閉じた式の厳密解（製造解）",
        "切り方": "無い：領域の全体のノルム",
    },
}


def tools():
    ok = {}
    pr = Prob(XI0, XJ0, 1e3)
    S = assemble(16, pr, 6)
    ue = nodal_exact(S, pr)
    # 弱い形の残差：厳密解そのもの（補間ではない）を入れる：a(U, φ) を、求積で直に
    res = -S["rhs"].copy()
    for dofs, B, dB, xq, w, rq, hvq, xl, xr, Be in S["cells"]:
        U, dU = pr.U(xq % 1.0, hvq)
        res[dofs] += B.T @ (w * rq * U) + dB.T @ (w * rq * dU) / pr.k ** 2
    v = float(np.abs(res).max() / np.abs(S["rhs"]).max())
    ok["K1"] = v <= 1e-9
    print("(K1) 厳密解の、弱い形の残差の最大 ÷ 右辺の最大 %.1e  %s" % (v, "当たり" if ok["K1"] else "外れ"))
    e4 = [run_smooth(N, 4) for N in (16, 32)]
    e6 = [run_smooth(N, 6) for N in (16, 32)]
    ok["K2"] = 6.0 <= e4[0] / e4[1] <= 10.0 and 24.0 <= e6[0] / e6[1] <= 40.0
    print("(K2) 一様な密度・界面の節点なし・滑らかな解：エネルギーの誤差 s = 4：%.3e・%.3e（比 %.1f）、s = 6：%.3e・%.3e（比 %.1f）  %s" % (e4[0], e4[1], e4[0] / e4[1], e6[0], e6[1], e6[0] / e6[1], "当たり" if ok["K2"] else "外れ"))
    eg, ei, tab, S, coef, pr = run(16, XI0, XJ0, 1e3, 6)
    en_h, en_s = 0.0, 0.0
    ends = []
    for dofs, B, dB, xq, w, rq, hvq, xl, xr, Be in S["cells"]:
        Uh, dUh = B @ coef[dofs], dB @ coef[dofs]
        ends.append(Be @ coef[dofs])
        en_h += float((w * rq * (Uh ** 2 + (dUh / pr.k) ** 2)).sum())
        Us, Vs = pr.star(xq % 1.0, hvq)
        en_s += float((w * rq * (Us ** 2 + Vs ** 2)).sum())
    jump = max(abs(ends[c][1] - ends[(c + 1) % len(ends)][0]) for c in range(len(ends)))
    ok["K3"] = jump <= 1e-10 and en_h <= en_s * (1.0 + 1e-12)
    print("(K3) 再構築した U_h の、節点での跳びの最大 %.1e（連続 ⇒ 面の流束は 1 つ：`V_h = −U_h′/k` と合わせて、発散は厳密に 0）。エネルギー `‖u_h‖²` %.6e ≤ `‖u*‖²` %.6e  %s" % (jump, en_h, en_s, "当たり" if ok["K3"] else "外れ"))
    ea = run(32, xI_theta(32, 0.2499), XJ0, 1e3, 6)[0]
    eb = run(32, xI_theta(32, 0.2501), XJ0, 1e3, 6)[0]
    ok["K4"] = abs(ea - eb) <= 0.01 * eb
    print("(K4) 未知数の取り替えの境：θ = 0.2499（取り替えあり）%.6e、θ = 0.2501（なし）%.6e（差 %.2f%%）  %s" % (ea, eb, 100.0 * abs(ea - eb) / eb, "当たり" if ok["K4"] else "外れ"))
    ef = run(32, XI0, XJ0, 1e3, 6)[0]
    en = run(32, XI0, XJ0, 1e3, 6, fitted=False)[0]
    ok["S1 感度"] = en > 100.0 * ef
    print("(S1 感度) r = 1e3・N = 32・s = 6：界面の節点を入れない形のエネルギーの誤差 %.3e、入れた形 %.3e（比 %.1e）  %s" % (en, ef, en / ef, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def run_smooth(N, s):
    """一様な密度・折れの無い解（K の係数を 0 に）・界面の節点なし。"""
    pr = Prob(XI0, XJ0, 1.0)
    pr.cout = 1.0                                           # K′ が両側で同じ ⇒ 周期でない 1 次式になるので、下で K を消す
    pr.K = lambda x, hv: (np.zeros_like(np.asarray(x, float)), np.zeros_like(np.asarray(x, float)))   # noqa: E731
    S = assemble(N, pr, s, fitted=False)
    coef = np.linalg.solve(S["A"], S["rhs"])
    return err(S, pr, coef)[0]


def main():
    keys = list(PRED)
    res = {}
    worst, readable = 0.0, True
    slopes_ok = True
    for s in (4, 6):
        for r in (10.0, 1e3, 1e-3):
            E = [run(N, XI0, XJ0, r, s)[:2] for N in (16, 32, 64, 128)]
            if min(e[1] for e in E) <= 1e-11:
                readable = False
            worst = max(worst, max(e[0] / e[1] for e in E))
            sl = [math.log(E[i][0] / E[i + 1][0]) / math.log(2.0) for i in range(3)]
            av = math.log(E[1][0] / E[3][0]) / (2.0 * math.log(2.0))
            slopes_ok = slopes_ok and av >= (2.5 if s == 4 else 4.5)
            print("    s = %d r = %-6g：エネルギーの誤差（N = 16・32・64・128）%s、傾き %s、32 → 128 の平均 %.2f｜Galerkin ÷ 補間 %s" % (
                s, r, "・".join("%.3e" % e[0] for e in E), "・".join("%.2f" % x for x in sl), av, "・".join("%.6f" % (e[0] / e[1]) for e in E)), flush=True)
    scan_ok = True
    for r in (1e3, 1e-3):
        E = [run(32, xI_theta(32, th), XJ0, r, 6)[:2] for th in THS]
        worst = max(worst, max(e[0] / e[1] for e in E))
        ref = E[THS.index(0.5)][0]
        mx = max(e[0] for e in E)
        scan_ok = scan_ok and mx <= 3.0 * ref
        print("    θ の走査 r = %-6g：エネルギーの誤差 %s（θ = 0.5 の値 %.3e、最大 ÷ それ %.2f）｜Galerkin ÷ 補間の最大 %.6f" % (
            r, "・".join("%.3e" % e[0] for e in E), ref, mx / ref, max(e[0] / e[1] for e in E)), flush=True)
    res[keys[0]] = bool(readable and worst <= 1.0 + 1e-6)
    print("P1：Galerkin の誤差 ÷ 補間の誤差 の最大 %.8f%s  %s" % (worst, "" if readable else "（読めない組が在る）", "当たり" if res[keys[0]] else "外れ"))
    res[keys[1]] = bool(slopes_ok)
    print("P2：エネルギーの誤差の、N = 32 → 128 の平均の傾き（s = 4 で 2.5 以上、s = 6 で 4.5 以上）  %s" % ("当たり" if slopes_ok else "外れ"))
    res[keys[2]] = bool(scan_ok)
    print("P3：θ の走査：誤差の最大 ÷ θ = 0.5 の値 ≤ 3  %s" % ("当たり" if scan_ok else "外れ"))
    return res


def measure_norms():
    """測るだけ（174.3 節）：相（軽・重）と場所（near：界面から 3h 以内。far：1/8 より遠い）ごとの、法線の流束 U と接線の速度 V の誤差の最大と、傾き。s = 4・6、r = 1e3・1e-3、N = 32・64・128。"""
    for s in (4, 6):
        for r in (1e3, 1e-3):
            T = [run(N, XI0, XJ0, r, s)[2] for N in (32, 64, 128)]
            for key in sorted(T[0]):
                if key[1] == "mid" or not all(key in t for t in T):
                    continue
                v = [t[key] for t in T]
                sl = ["%.2f" % (math.log(v[i] / v[i + 1]) / math.log(2.0)) if min(v[i], v[i + 1]) > 1e-13 else "—" for i in range(2)]
                print("s = %d r = %-6g %s・%-4s・%s：%s（傾き %s）" % (s, r, key[0], key[1], key[2], "・".join("%.3e" % x for x in v), "・".join(sl)), flush=True)


def measure_cond():
    """測るだけ（174.3 節）：Galerkin の行列の条件数（対角で尺度を取った後）と、界面の位置 θ。N = 32、s = 6、r = 1e3・1e-3。並べる物：未知数の取り替えをしない時（θ = 1e-3 まで）。"""
    for r in (1e3, 1e-3):
        row = []
        for th in THS:
            S = run(32, xI_theta(32, th), XJ0, r, 6)[3]
            d = 1.0 / np.sqrt(np.diag(S["A"]))
            ev = np.linalg.eigvalsh(d[:, None] * S["A"] * d[None, :])
            row.append("%.2e" % (ev[-1] / ev[0]))
        row2 = []
        for th in (1e-3, 0.05, 0.2):
            S = run(32, xI_theta(32, th), XJ0, r, 6, swap=False)[3]
            d = 1.0 / np.sqrt(np.diag(S["A"]))
            ev = np.linalg.eigvalsh(d[:, None] * S["A"] * d[None, :])
            row2.append("%.2e" % (ev[-1] / ev[0]))
        print("r = %-6g｜条件数（θ = %s）%s｜取り替えなし（θ = 1e-3・0.05・0.2）%s" % (r, "・".join("%g" % t for t in THS), "・".join(row), "・".join(row2)), flush=True)


def measure_ratio():
    """測るだけ（174.3 節）：密度比を振った時の、相ごとの誤差（N = 32、s = 6、界面 0.3137・0.7071）。エネルギーの誤差、補間の誤差との比、軽い相・重い相の far の U・V の誤差。"""
    for r in (1.0 + 1e-9, 10.0, 1e2, 1e3, 1e4, 1e-1, 1e-2, 1e-3, 1e-4):
        eg, ei, tab, S, coef, pr = run(32, XI0, XJ0, r, 6)
        print("r = %-8g｜エネルギー %.3e（÷ 補間 %.4f）｜軽・far U %.3e・V %.3e｜重・far U %.3e・V %.3e｜軽・near V %.3e｜重・near V %.3e" % (
            r, eg, eg / ei, tab[("軽", "far", "U")], tab[("軽", "far", "V")], tab[("重", "far", "U")], tab[("重", "far", "V")], tab[("軽", "near", "V")], tab[("重", "near", "V")]), flush=True)


def measure_swapoff():
    """測るだけ（174.3 節の足し。C の #482 7665690751 の文 4：θ の端の数を C が再現できなかった件）：界面の節点が格子の節点に近い時（θ → 0・1）に、
    未知数の取り替え（値と「差 ÷ 間隔 × h」。基底の列を、行列を組む前に組み合わせる：`assemble` の `C`）を、する時・しない時の、
    エネルギーの誤差（Galerkin）と、補間の誤差（厳密解の節点の値を入れた物：連立を解かない）。N = 32、s = 6、r = 1e3・1e-3。
    見込みは置かない。C の実装の悪化の原因の特定ではない（D の台本の中で、取り替えを切った時に何が起きるか、だけ）。"""
    ths = (1e-3, 1e-4, 1e-5, 1e-6, 1.0 - 1e-3, 1.0 - 1e-4, 1.0 - 1e-5, 1.0 - 1e-6)
    for r in (1e3, 1e-3):
        for th in ths:
            a = run(32, xI_theta(32, th), XJ0, r, 6)
            b = run(32, xI_theta(32, th), XJ0, r, 6, swap=False)
            print("r = %-6g θ = %-12.10g｜取り替えあり：Galerkin %.3e・補間 %.3e｜取り替えなし：Galerkin %.3e・補間 %.3e（なし ÷ あり %.3g）" % (
                r, th, a[0], a[1], b[0], b[1], b[0] / a[0]), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"norms": measure_norms, "cond": measure_cond, "ratio": measure_ratio, "swapoff": measure_swapoff}, PRED, TOOLS, __file__)
