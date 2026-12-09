"""#482 順 102：2 次元・斜めの直線の界面での、随伴として作る形 + 各相の CCD の片側の閉じ方（62 節の (d) を、向きごとに当てた形）と、基準（T = I）の、
構造の確かめと「最小の組」。門つき（`_template.entry7`）。
**方式：CCD〔結合〕から導いた `T = I − (h²/24)D₂`（線ごと・相ごとに、ライブラリの `extrapolate` の閉じ方）。既に在る部品の組み合わせで、新しい方式の設計ではない。
A の模型の代わりではない（角度 1 つ・比 1 つ・格子 3 つ）。ライブラリのコードは、呼ぶだけ。未監修。**

読んだコード：`basilisk_cupy/discretization/ccd.py` 48〜49 行、`ccd_matrices` 84〜123 行（**`extrapolate` の壁の行 116〜118 行。分岐：6 セルより短い線は呼べない（87〜88 行）：
  この台本では、相の区間が 6 より短い所は `T = I` にする**）。`design/checks/482_101_adjoint_library.py`（1 次元の同じ形。関数は読み込まず、同じ式を 2 次元に書いた）。

形（64 節）：未知数は節点 `(ih, jh)` の u。x の向きの線（j を固定）と y の向きの線（i を固定）のそれぞれに、1 次元の形を当てる：
  線の上の区間 g の抵抗 `R_g = ∫_g ds/β`（界面が切る区間は `ah/β_左 + (1 − a)h/β_右`）、`T`（相の区間ごとの塊。切られた区間は 1）、`b = 1/(TᵀR)`、
  `L = −(1/h) Σ_線 (Dm T) b (Dm T)ᵀ`。式 `L u = f(x_i, y_j)`、`f = ∇·(β∇u)`。
  界面：直線 `z = n·x = z₁, z₂`（mod 1。n は整数のベクトル）。相 + は `z₁ < z < z₂`。β = 1（相 −）・r（相 +）。
  製造解：`u = V(z) cos(2πw)`、`w = −n_y x + n_x y`。V は連続、`βV′` は連続（跳びの条件 `[u] = 0`・`[β∂_n u] = 0` を満たす）。**界面に沿う向きの勾配 `∂_s u` は 0 でない。**
  右辺 f は界面で連続（`V⁺″` をそう選ぶ）：節点の点の値を右辺にしても、求積の 1 次の誤りが出ない。

式（64.1 節）：`β∂_x u = n_x (β∂_n u) + s_x β ∂_s u`。界面で `[β∂_x u] = s_x [β] ∂_s u`（`s_x ≠ 0`・`[β] ≠ 0`・`∂_s u ≠ 0` なら跳ぶ）。
  切られた区間の 2 点・抵抗の形の流束は `n_x F_n + β_調和 s_x ∂_s u`：どちらの側の x の流束とも `O(1)` 違う。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 既知の答え：界面を格子にそろえた時（n = (1, 0)。位相は両方の格子で 0.5）、基準（T = I）の解の誤差の傾き（N = 32 → 64、比 10）が 2 ± 0.35（1 次元の結果に戻る）。
    (T5) 〔#422 の F の対策 7451120923〕比べの成立：界面の式から出した切片の集合が、T1 の 2 つの格子で同じ。1 回目の T1 の組（32・48、位置を固定）は「違う」と出る事。
         M0 の格子（斜め、位置を固定）の集合が同じかを印字する（違えば、M0 の傾きは次数として読まない）。
    (S1 感度) 対称の物差し：勾配の側を `T` にした形（随伴でない）は、`‖L − Lᵀ‖/‖L‖` が 1e-3 以上（N = 16、n = (1, 2)）。
    (M0 最小の組：値を出すだけ) n = (1, 2)、比 10、N = 32・48・64：基準と (d) の、解の誤差（際・内部）と傾き。
  `--read`：見込みは PRED（構造だけ）。 `--measure cause`：原因の切り分け（沿う勾配を 0 にした製造解、比 1）の値（測るだけ）。

実行の記録
  `--tools` 1 回目（コミット 5674eda）：**(T1) 外れ**（傾き 0.53、誤差 1.40e-2 → 1.13e-2）。(M0) の値（際 0.09〜0.16、傾き 0.2〜1.3）は、同じ誤りの下の物で、使わない。
    D の組み方の誤り 2 つ：(i) 製造解の右辺 f が界面で跳ぶのに、節点の点の値を右辺にした（1 次の誤り：順 98 の求積の式）。(ii) T1 の 2 つの格子で、界面の位相が違った（51 節と同じ型）。
    直し：(i) 製造解の `V⁺″` を、f が界面で連続になる値に。(ii) T1 は位相を 0.5 にそろえ、格子 32 → 64。
  `--tools` 2 回目（コミット 7ed20fe）：(T1) 傾き 1.91（1.64e-2 → 4.36e-3）｜ (S1 感度) 3.06e-1 ｜ (M0) n = (1, 2)・比 10・N = 32・48・64：
    基準：解・際 1.24e-1・7.78e-2・4.13e-2（傾き 1.14・2.20）、内部 8.22e-2・4.43e-2・2.72e-2（1.53・1.69）。
    (d)：解・際 1.15e-1・7.10e-2・3.94e-2（1.18・2.04）、内部 9.20e-2・5.36e-2・3.49e-2（1.33・1.49）。短い区間 0。全て当たり。
  `--read`（コミット c7b61dc。見込み 1 本、当たり）：Z1 の 3 組（比 1・10・1e3）：対称からの外れ 3.6e-17〜7.0e-17、固有値の最大 ÷ 大きさ ≤ 3.6e-16、列の和 ≤ 2.8e-16、b の最小 32.0・23.5・23.5（> 0）、短い区間 0。
  `--ack 0` → `--measure cause`（測るだけ。n = (1, 2)、N = 32・48・64、解の誤差 ÷ 解の大きさ）
    沿う勾配 0（u = V(z)）・比 10：基準 際 3.01e-2・1.18e-2・3.37e-3（傾き 2.30・4.37）、内部 2.78e-2・1.03e-2・4.28e-3（2.44・3.06）｜ (d) 際 7.01e-2・3.02e-2・1.89e-2（2.08・1.62）、内部 7.01e-2・2.29e-2・1.10e-2（2.75・2.56）
    沿う勾配あり・比 1：基準 際 4.01e-2・1.73e-2・8.99e-3（2.08・2.27）、内部 3.57e-2・1.42e-2・8.03e-3（2.27・1.98）｜ (d) 際 3.17e-3・9.06e-4・6.60e-4（3.09・1.10）、内部 2.17e-3・6.18e-4・2.78e-4（3.10・2.77）
  `--tools` 3 回目（コミット 941eae2。道具の行 T5 を足した後）：(T5) T1 の格子 32・64 で切片の集合が同じ True、1 回目の T1 の組（32・48、位置を固定）で False、M0 の格子 32・48・64（斜め、位置を固定）で False：**M0 の傾きは、次数として読まない**。全て当たり。
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry7, phases_match  # noqa: E402

Z1, Z2 = 0.25 + 0.0137, 0.75 + 0.0137
TWO_PI = 2 * math.pi
KW = 1.0                                               # 沿う向きの波数の倍率（0 にすると u = V(z)：沿う勾配が 0 の対照）

TOOLS = {
    "T1": {"長さ": "該当しない：静的。格子 32 → 64（位相 0.5 にそろえた）"},
    "T5": {"長さ": "該当しない：格子の表（界面の式から出した切片の集合）"},
    "S1 感度": {"長さ": "該当しない：行列の対称性"},
    "M0": {"長さ": "該当しない：静的。格子 32・48・64（最小の組。相 + の y の線の区間は 7・11・15）"},
}

PRED = {
    "Z1 2 次元でも、構造（対称・半負定値・保存・重みの正値）は作りで成り立つ": {
        "線": "n = (1, 2)、N = 32、比 r = 1・10・1e3 の 3 組で：`‖L − Lᵀ‖ ÷ ‖L‖` ≤ 1e-10、固有値の最大 ≤ 1e-9 × 固有値の大きさの最大、`|1ᵀL| ÷ 列の絶対値の和の最大` ≤ 1e-10、全ての線の `b` > 0",
        "見積もり": "向きごとの作用素は、線ごとの `−(DmT) b (DmT)ᵀ` の直和（定理 59-1）。和も対称・半負定値で、列の和は 0",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "相の区間が 6 より短い線は `T = I`（その本数を印字する）",
        "床": "該当しない：行列の恒等式（丸め 1e-13、線 1e-10）",
        "最小": "該当しない：数え上げでない（1 次元の同じ構造は 482_101 の Y1 で 9 組：対称からの外れ ≤ 4.8e-16、`b h/β` 0.754〜1.457）",
    },
}


class Vprof:
    """V(z)：相 −（周期の sin）と、相 +（[z1, z2] の 5 次の Hermite + 両端で 3 重に消える山）。V は連続、βV′ は連続。"""

    def __init__(self, r):
        self.r = r
        L = Z2 - Z1
        tgt = []
        for z in (Z1, Z2):
            # 2 階の目標：右辺 f = β|n|²(V″ − 4π²V) cos が界面で連続になる値（β⁺V⁺″ = β⁻V⁻″ − 4π²V(β⁻ − β⁺)）。
            # 〔直し〕はじめは 0.7 V⁻″：f が界面で跳び、節点の点の値の右辺が 1 次の誤りを持った（順 98 の求積の式と同じ。道具の行 T1 が止めた）
            tgt += [self.m(z, 0), self.m(z, 1) / r * L, (self.m(z, 2) - (TWO_PI * KW) ** 2 * self.m(z, 0) * (1.0 - r)) / r * L * L]
        A = np.zeros((6, 6))
        for row, (t, k) in enumerate(((0.0, 0), (0.0, 1), (0.0, 2), (1.0, 0), (1.0, 1), (1.0, 2))):
            for mm in range(k, 6):
                A[row, mm] = math.factorial(mm) / math.factorial(mm - k) * (t ** (mm - k))
        self.c = np.linalg.solve(A, np.array(tgt))

    @staticmethod
    def m(z, k):
        return TWO_PI ** k * np.sin(TWO_PI * z + 0.3 + k * math.pi / 2)

    def p(self, z, k):
        P = np.polynomial.polynomial
        L = Z2 - Z1
        t = (z - Z1) / L
        q = math.pi * t
        zp = math.pi / L
        b0 = (3 * np.sin(q) - np.sin(3 * q)) / 4
        b1 = (3 * np.cos(q) - 3 * np.cos(3 * q)) / 4 * zp
        b2 = (-3 * np.sin(q) + 9 * np.sin(3 * q)) / 4 * zp ** 2
        amp = 0.5
        if k == 0:
            return P.polyval(t, self.c) + amp * b0
        if k == 1:
            return P.polyval(t, P.polyder(self.c)) / L + amp * b1
        return P.polyval(t, P.polyder(self.c, 2)) / L ** 2 + amp * b2

    def d(self, z, k):
        zz = np.mod(z, 1.0)
        plus = (zz > Z1) & (zz < Z2)
        return np.where(plus, self.p(zz, k), self.m(z, k)), plus


def line_op(beta_nodes, zs, dz, h, r, mode):
    """1 本の線（周期、N 節点）の作用素 −(1/h)(Dm T) b (Dm T)ᵀ と、(b, T, R, 切られた区間, 短い区間の数)。zs：節点の z、dz：1 区間での z の増え方。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    n = beta_nodes.size
    bl = beta_nodes
    br = np.roll(beta_nodes, -1)
    cut = bl != br
    R = h / bl
    for g in np.nonzero(cut)[0]:
        z0 = zs[g] % 1.0
        cands = [((zc - z0) % 1.0) / dz for zc in (Z1, Z2)]
        a = min(c for c in cands if 0.0 <= c <= 1.0)
        R[g] = a * h / bl[g] + (1 - a) * h / br[g]
    T = np.eye(n)
    short = 0
    if mode != "identity":
        pure = ~cut
        if cut.any():
            start = int(np.nonzero(cut)[0][0])
            order = [(start + 1 + k) % n for k in range(n)]
            run = []
            for g in order:
                if pure[g]:
                    run.append(g)
                else:
                    if len(run) >= 6:
                        D2 = ccd_matrices(len(run), h, "extrapolate", "extrapolate")[1]
                        T[np.ix_(run, run)] = np.eye(len(run)) - (h * h / 24.0) * D2
                    elif run:
                        short += 1
                    run = []
        else:
            D2 = ccd_matrices(n, h, "periodic", "periodic")[1]
            T = np.eye(n) - (h * h / 24.0) * D2
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    Tg = T if mode == "nonadjoint" else T.T
    b = 1.0 / (Tg @ R)
    A = Dm @ T
    return -(A @ np.diag(b) @ (Tg @ Dm.T)) / h, b, short


def assemble(N, nvec, r, mode):
    h = 1.0 / N
    nx, ny = nvec
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    Z = (nx * I + ny * J) * h
    plus = (np.mod(Z, 1.0) > Z1) & (np.mod(Z, 1.0) < Z2)
    beta = np.where(plus, r, 1.0)
    L = np.zeros((N * N, N * N))
    bmin, short = float("inf"), 0
    for j in range(N):                                   # x の向きの線
        idx = np.arange(N) * N + j
        if nx == 0:
            Lop, b, s = line_op(beta[:, j], Z[:, j], 1e-30, h, r, mode)
        else:
            Lop, b, s = line_op(beta[:, j], Z[:, j], nx * h, h, r, mode)
        L[np.ix_(idx, idx)] += Lop
        bmin, short = min(bmin, float(b.min())), short + s
    for i in range(N):                                   # y の向きの線
        idx = i * N + np.arange(N)
        if ny == 0:
            Lop, b, s = line_op(beta[i, :], Z[i, :], 1e-30, h, r, mode)
        else:
            Lop, b, s = line_op(beta[i, :], Z[i, :], ny * h, h, r, mode)
        L[np.ix_(idx, idx)] += Lop
        bmin, short = min(bmin, float(b.min())), short + s
    return L, beta, Z, bmin, short


def exact(N, nvec, r):
    h = 1.0 / N
    nx, ny = nvec
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    Z = (nx * I + ny * J) * h
    Wc = (-ny * I + nx * J) * h
    V = Vprof(r)
    v0, plus = V.d(Z, 0)
    v2, _ = V.d(Z, 2)
    nn = float(nx * nx + ny * ny)
    cw = np.cos(TWO_PI * KW * Wc)
    u = v0 * cw
    beta = np.where(plus, r, 1.0)
    f = beta * nn * (v2 - (TWO_PI * KW) ** 2 * v0) * cw
    return u, f, Z


def errors(N, nvec, r, mode):
    L, beta, Z, bmin, short = assemble(N, nvec, r, mode)
    u, f, _ = exact(N, nvec, r)
    fv = f.ravel() - f.mean()
    n2 = N * N
    scale = float(np.abs(np.diag(L)).max())
    L -= scale / n2                                      # 定数のベクトルの向きだけをずらす（階数 1）：正則にする
    sol = np.linalg.solve(L, fv)
    e = (sol - u.ravel())
    e = (e - e.mean()).reshape(N, N)
    zz = np.mod(Z, 1.0)
    dist = np.minimum(np.abs(zz - Z1), np.abs(zz - Z2))
    width = 4.0 * max(abs(nvec[0]), abs(nvec[1])) / N
    near = dist <= width
    far = dist >= 0.1
    amp = float(np.abs(u - u.mean()).max())
    return float(np.abs(e[near]).max()) / amp, float(np.abs(e[far]).max()) / amp, short


def set_iface(z1, z2):
    global Z1, Z2
    Z1, Z2 = z1, z2


def slopes(v, grids):
    return [math.log(v[i] / v[i + 1]) / math.log(grids[i + 1] / grids[i]) for i in range(len(v) - 1)]


def tools():
    ok = {}
    g = (32, 64)
    keep = (Z1, Z2)
    ev = []
    for N in g:                                            # 〔直し〕位相を両方の格子で 0.5 にそろえる（はじめは位置を固定して、位相が 0.44・0.66 と違った）
        set_iface((round(0.25 * N) + 0.5) / N, (round(0.75 * N) + 0.5) / N)
        ev.append(errors(N, (1, 0), 10.0, "identity"))
    set_iface(*keep)
    s = slopes([max(e[0], e[1]) for e in ev], g)[0]
    ok["T1"] = abs(s - 2.0) <= 0.35
    print("(T1) 界面を格子にそろえた時の基準の傾き %.2f（誤差 %.2e → %.2e）  %s" % (s, max(ev[0][:2]), max(ev[1][:2]), "当たり" if ok["T1"] else "外れ"))
    t5 = phases_match(g, (1, 0), lambda N: [(round(0.25 * N) + 0.5) / N, (round(0.75 * N) + 0.5) / N], show=False)
    t5_old = phases_match((32, 48), (1, 0), lambda N: [keep[0], keep[1]], show=False)      # 1 回目の T1 の組：位相が違う事を、物差しが見分けるか
    m0_same = phases_match((32, 48, 64), (1, 2), lambda N: [keep[0], keep[1]], show=False)
    ok["T5"] = t5 and not t5_old
    print("(T5) 比べの成立（切片の集合）：T1 の格子 32・64 で同じ %s、1 回目の T1 の組（32・48、位置を固定）で同じ %s ｜ M0 の格子 32・48・64（斜め、位置を固定）で同じ %s：**M0 の傾きは、次数として読まない**  %s"
          % (t5, t5_old, m0_same, "当たり" if ok["T5"] else "外れ"))
    L = assemble(16, (1, 2), 10.0, "nonadjoint")[0]
    a = float(np.abs(L - L.T).max() / np.abs(L).max())
    ok["S1 感度"] = a >= 1e-3
    print("(S1 感度) 随伴でない形の対称からの外れ %.2e  %s" % (a, "当たり" if ok["S1 感度"] else "外れ"))
    grids = (32, 48, 64)
    for mode, nm in (("identity", "基準（T = I）"), ("adjoint", "(d) 随伴の対 + ライブラリの閉じ方")):
        ev = [errors(N, (1, 2), 10.0, mode) for N in grids]
        print("(M0 最小の組) %s：解・際 %s（傾き %s）｜ 解・内部 %s（傾き %s）｜ T = I にした短い区間の数 %s"
              % (nm, "・".join("%.2e" % e[0] for e in ev), "・".join("%.2f" % v for v in slopes([e[0] for e in ev], grids)),
                 "・".join("%.2e" % e[1] for e in ev), "・".join("%.2f" % v for v in slopes([e[1] for e in ev], grids)), "・".join(str(e[2]) for e in ev)))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    okZ = True
    for r in (1.0, 10.0, 1e3):
        L, beta, Z, bmin, short = assemble(32, (1, 2), r, "adjoint")
        sym = float(np.abs(L - L.T).max() / np.abs(L).max())
        ev = np.linalg.eigvalsh(0.5 * (L + L.T))
        cons = float(np.abs(L.sum(axis=0)).max() / np.abs(L).sum(axis=0).max())
        hit = sym <= 1e-10 and ev.max() <= 1e-9 * abs(ev.min()) and cons <= 1e-10 and bmin > 0
        okZ = okZ and hit
        print("Z1 r = %g：対称からの外れ %.1e、固有値の最大 ÷ 大きさ %.1e、列の和 %.1e、b の最小 %.3e（> 0）、T = I にした短い区間 %d  %s"
              % (r, sym, ev.max() / abs(ev.min()), cons, bmin, short, "当たり" if hit else "外れ"))
    res["Z1 2 次元でも、構造（対称・半負定値・保存・重みの正値）は作りで成り立つ"] = okZ
    return res


def main_cause():
    """測るだけ（原因の切り分け）：n = (1, 2)、N = 32・48・64。(i) 沿う勾配を 0 にした製造解（u = V(z)）、比 10。(ii) 比 1（界面なしと同じ係数）、沿う勾配あり。"""
    global KW
    grids = (32, 48, 64)
    for label, kw, r in (("沿う勾配 0（u = V(z)）・比 10", 0.0, 10.0), ("沿う勾配あり・比 1", 1.0, 1.0)):
        KW = kw
        for mode, nm in (("identity", "基準"), ("adjoint", "(d)")):
            ev = [errors(N, (1, 2), r, mode) for N in grids]
            print("%s %s：解・際 %s（傾き %s）｜ 解・内部 %s（傾き %s）"
                  % (label, nm, "・".join("%.2e" % e[0] for e in ev), "・".join("%.2f" % v for v in slopes([e[0] for e in ev], grids)),
                     "・".join("%.2e" % e[1] for e in ev), "・".join("%.2f" % v for v in slopes([e[1] for e in ev], grids))))
    KW = 1.0


if __name__ == "__main__":
    entry7(tools, main, {"cause": main_cause}, PRED, TOOLS, __file__)
