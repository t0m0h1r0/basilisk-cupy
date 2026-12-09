"""#482 順 15：壁の重み（H_c・H_v）の塊を大きくして作り直した時、移流の歪対称の形に要る「随伴の補間の対」が端 3 次に届くか。
小さい線形の式だけ（ソルバーは動かさない）。

背景（順 3、PR #484。未監修）  補間 I_c（頂点 → 中心）と I_v = H_v^{-1} I_c^T H_c（中心 → 頂点）の両方が端で s_I 次なら、H_c と H_v の求積が、
    壁で 0 になる 2 s_I 次式まで一致しなければならない。いまの塊（H_c 5 点、H_v 6 点 + 壁の頂点）では s_I = 2 まで。
ここで解く式（h = 1、壁 x = 0、頂点 v = 0, 1, ..、中心 c + 1/2）
    未知数：G1 のコンパクトな閉じ方（`268_g1_compact_selection.system`：B = H_v A の R 行 × (R + 3) 列、H_v(1..R)、H_v,0）と、
            補間の壁の側の Rc 行（頂点 0..Rc+2 の成分）。H_c（K_c 点）は与える。**H_v は、閉じ方と補間の対の両方の式に入る共通の未知数。**
    式：閉じ方の式（端 3 次：`system` の拘束。4 次式の行は目的の側で、ここでは使わない）
        ＋ 補間の行（I_c x^k = x_c^k、k = 0..s_I）＋ 補間の列（内部の頂点 v >= 1 で Σ_c I_c[c][v] H_c,c x_c^k = H_v,v x_v^k、k = 0..s_I）。
        H_c を与えれば、全体は (B, H_v, H_v0, I_c) について線形。
    H_c の取り方：K_c = 5（一意）。K_c >= 6 は「m4」= 4 次式まで正確な求積の、内部の延長からの最小ノルム。K_c >= 7 は「e6」= 6 次式まで正確
        （モーメント Σ d ξ^m = B_{m+1}(1/2)/(m+1)：0, −1/24, 0, 7/960, 0, −31/8064, 0）の最小ノルム、も試す。
    解の選び方：内部の行の延長（B = 内部の A の行、H_v = 1、H_v0 = 1/2、I_c = 内部の 6 点）からの最小ノルムの解。
        それで重みが正にならない時だけ、線形計画（重みの最小値を最大にする。未知数は延長から ±3 の箱の中）で、正の重みの解があるかを見る。
    内部：A は (−17, 308, 5178, 308, −17)/5760、補間は (3, −25, 150, 150, −25, 3)/256。

2 段の実行（#422 の D の対策：道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`（答えの分かっている場合だけ。読む量〔s_I = 3 の残差・重み〕は出さない）
    (T1) 閉じ方だけ（補間の式なし）、(K_c, R) = (5, 6)：最小ノルムの解が、G1 の S-min（`select(hc, "min")`）と一致（1e-10）。D・G の端が 3 次式まで正確（1e-9）。
    (T2) 求積：H_c の m4（K_c = 5..8）が 4 次式まで、e6（K_c = 7・8）が 6 次式まで、[0, 1] の積分に正確（N = 64、両端に置く。1e-12）。
         K_c = 5 の m4 は G1 の重み（1.1578, 0.6158, 1.3724, 0.8182, 1.0358）と一致（1e-12）。
    (T3) s_I = 2、(5, 6)：式が解け（残差 1e-10 以下）、重みが正、I_c・I_v が端で 2 次式まで正確（1e-9）、内部で 5 次式まで（1e-7）
         （順 3 の確かめ 2 と同じ向き。そちらは H_v を S-acc に固定した値）。
    (T4) 読む行の全ての (K_c, 取り方, R) で、式が組めて、解く所まで通る（式の数・未知数の数だけを出す。値は出さない）。
  2 段目（見込みを固定してから。引数なし）：s_I = 3 の、下の塊の組の全て。
    組：(K_c, 取り方, R) = (5, m4, 6)・(5, m4, 7)・(5, m4, 8)・(6, m4, 7)・(6, m4, 8)・(7, m4, 8)・(7, e6, 7)・(7, e6, 8)・(8, e6, 8)・(8, e6, 9)・(8, m4, 9)。Rc = max(K_c, R) + 2。
    読む量：残差、H_c・H_v・H_v0 の最小値、A の条件数（N = 64）、閉じ方の端の 3 次式までの誤差、補間の対の端の 3 次式まで・内部の 5 次式までの誤差。
    語（固定）
      「作れる」：ある組で、残差 1e-10 以下、全ての重みが 0.1 以上、A の条件数 10 以下、閉じ方の端 3 次式まで 1e-9、補間の対の端 3 次式まで 1e-9・
                  内部 5 次式まで 1e-7（最小ノルムの解か、線形計画の解のどちらかで）。その組と係数を出す。
      「式は解けるが、線を満たさない」：残差 1e-10 以下の組はあるが、どの組も、重み・条件数・精度の線のどれかを外す（どれを外すかを書く）。
      「この範囲の塊では解けない」：全ての組で残差が 1e-10 を超える。
実行：python design/checks/482_15_pair_blocks.py --tools    →    （見込みを固定）    →    python design/checks/482_15_pair_blocks.py

1 段目の記録（`--tools`。2 段目より前に流した。この記録だけのコミットを先に置く）
  (T1) 当たり：残差 1.4e-14、S-min との差 1.9e-14、端 3 次式まで 1.6e-13、条件数 1.34。
  (T2) 当たり：求積の誤差 0〜2.7e-15（6 通り）、K_c = 5 の G1 の重みとの差 5.6e-15。
  (T3) 当たり：s_I = 2、(5, 6) で残差 3.1e-14、重みの最小 0.695、補間の対 端 2 次式まで 1.6e-15・内部 5 次式まで 0（丸めなし）、閉じ方 1.7e-13、条件数 1.34。
  (T4) 当たり：11 組とも、式が組めて解く所まで通る（式 123〜168、未知数 149〜272、値は有限）。

2 段目の見込み（道具の行のコミット `b5b3064` の後、実行の前に固定）
  (P1) (5, m4, 6)（いまの塊）：残差が 1e-10 を超える（強：順 3 の確かめ 1・3 と同じ向き）。
  (P2) 塊を大きくした組のどれかで、残差 1e-10 以下（中：H_v の自由度が R − 4 個に増え、5 次式・6 次式の求積の一致の 2 式を入れられる）。
       H_c が 5 点のまま、H_v だけを大きくした (5, m4, 7)・(5, m4, 8) でも解ける（弱〜中）。
  (P3) 語は「作れる」（弱〜中）。線の内に入る組は、6 次式まで正確な H_c を使う (7, e6, 8)・(8, e6, 8)・(8, e6, 9) のどれか（弱）。
  外れが教えること：(P1) 外れ → 順 3 の読み（いまの塊では作れない）か、この台本の式が、順 3 の物と違う。(P2) 外れ →「この範囲の塊では解けない」：
  求積の一致のほかに、まだ数えていない拘束がある。(P3) 外れで (P2) 当たり →「式は解けるが、線を満たさない」：どの線（重みの正・条件数・精度）かを書く。

2 段目の結果（固定 `90cbacc`）：(P1) 当たり。**(P2)・(P3) 外れ**：11 組の全てで残差が 1e-10 を超える（2.4e-5〜3.1e-2）。語「この範囲の塊では解けない」。
  固定の読みのとおり「求積の一致のほかに、まだ数えていない拘束がある」。
切り分け（見込み無し。原因を言う前の確かめ）
  閉じ方だけは解ける（K_c <= R − 1 の組）。**補間の対だけ（H_v を自由にしても）が解けない**（残差 1.9e-5〜5.7e-5、H_c の取り方・R に依らない）。
  補間の対の式の整合の条件：行の式に v^i（i >= 1）を掛けて足した物と、列の式に x_c^k を掛けて足した物は、同じ二重の和なので、
      Σ_{c<Rc} H_c x_c^{i+k} − Σ_{1<=v<=Rc+2} H_v v^{i+k} = −γ(i, k)、  γ(i, k) = Σ_{1<=v<=Rc+2} v^i Σ_{c>=Rc} P[v−c+2] x_c^k（内部の補間の、切り口の双線形の形）。
  左辺は i + k だけで決まるので、**γ(i, k) が i + k だけの関数でなければ、どんな重みでも解は無い**。
  有理数の厳密な計算：6 点の内部（5 次式まで正確）では、i + k <= 4 の全ての組で一致し、**γ(3, 2) − γ(2, 3) = −15/128**（切り口の位置に依らない）。
  8 点の内部 (−5, 49, −245, 1225, 1225, −245, 49, −5)/2048（7 次式まで正確）では、i, k <= 3 の全ての組で一致。
  → 端 s_I 次の随伴の対には、内部の補間が 2 s_I 次式まで正確であることが要る（s_I = 3 なら 6 次式まで：対称な形では 8 点）。

3 段目：8 点の内部の補間で、端 3 次の対が作れるか（H_c の自由なモーメントも動かす）
  H_c = m4 の最小ノルム + (4 次式までのモーメントを変えない向き) t。t を、全体の式の最小二乗の残差が最小になるように動かす（`least_squares`、始点 t = 0）。
  組：(K_c, R) = (7, 8)・(7, 9)・(8, 9)・(8, 10)・(9, 10)。補間の壁の側の行は Rc = max(K_c, R) + 3。
  道具の行 `--tools8`（見込みの固定より前）
    (T5) γ の厳密な値：6 点で γ(3, 2) − γ(2, 3) = −15/128（Rc = 8・10）、ほかの組の差は 0。8 点で全ての差が 0。
    (T6) 一般化した式が、2 段目の値を再現：6 点、(7, e6, 8) の残差 3.4e-05、(5, m4, 6) の残差 1.7e-02（表示の桁まで）。
    (T7) 8 点、s_I = 2、(K_c, R) = (5, 6)（H_c は一意の 5 点）：解ける（残差 1e-10 以下）、重みが正、対の端 2 次式まで 1e-9、内部 7 次式まで 1e-7。
    (T8) t を動かす道具：s_I = 2、6 点、(7, 8) で、始点から残差 1e-10 以下に着く（t を動かさなくても解ける場合の通し）。
  道具の行の記録（`--tools8`。3 段目の読む行より前に流した）
    (T5) 当たり：6 点 γ(3,2) − γ(2,3) = −15/128（Rc = 8・10）、ほかは全て 0。8 点は全て 0。
    (T6) 当たり：(7, e6, 8) 3.4e-05、(5, m4, 6) 1.7e-02（2 段目と同じ）。1・2 段目の出力も、一般化の後に流し直して変わらない。
    (T7) 当たり：8 点、s_I = 2、(5, 6) で残差 3.6e-14、重みの最小 0.695、対の端 2 次式まで 8.9e-16、内部 7 次式まで 0、条件数 1.34。
    (T8) 当たり：残差 3.1e-14。ただし |t| = 0（始点で既に解けていて、t は動いていない）。**t が動く場合の通しは、道具の行では確かめられていない。**
  3 段目の見込み（道具の行のコミット `088f36e` の後、実行の前に固定。`--stage3`）
    (Q1) 6 点の内部：H_c の自由なモーメントを動かしても、5 組の全てで残差が 1e-10 を超える（強：整合の式の食い違い −15/128 は重みに依らない）。
    (Q2) 8 点の内部：5 組のどれかで、残差 1e-10 以下（中：残る拘束は、5 次・6 次のモーメントの関係だけ、という数え方）。
    (Q3) 語は「8 点の内部の補間なら作れる」（弱：H_c・H_v の正と、条件数 10 以下が同時に取れるかは分からない）。
    外れが教えること：(Q1) 外れ → 整合の式の導出の誤り。(Q2) 外れ → 8 点でも、まだ数えていない拘束がある（閉じ方の側の、切り口の形など）。
    (Q3) 外れで (Q2) 当たり → どの線（重みの正・条件数・精度）を外すかを書く。t の最適化が始点の近くの解しか見ないことは、限界として書く。
  3 段目の結果（固定 `4783807`）：**(Q1)・(Q2)・(Q3) 当たり**。6 点は 5 組とも残差 1.1e-5〜2.0e-5（解けない）。8 点は 5 組とも残差 1.1e-13〜4.5e-13、
    重みが正（H_c >= 0.579、H_v >= 0.627）、条件数 1.38〜1.55、閉じ方・補間の対とも端 3 次式まで正確。語「8 点の内部の補間なら作れる」。最も小さい塊 (7, 8)。
  記録（`--record3`。結果の後に足した。見込み無し）：(7, 8) の解の、なめらかな関数に対する端の誤差の次数は I_c 4.01・4.04、I_v 4.03・4.04、D 3.04・3.03、G 3.04・3.03。
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
from scipy.optimize import linprog

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CS = _load("cs", "268_g1_compact_selection.py")
PINNER = np.array([3.0, -25.0, 150.0, 150.0, -25.0, 3.0]) / 256.0     # 中心 c ← 頂点 c-2 .. c+3
P8 = np.array([-5.0, 49.0, -245.0, 1225.0, 1225.0, -245.0, 49.0, -5.0]) / 2048.0   # 中心 c ← 頂点 c-3 .. c+4（7 次式まで正確）
STENCIL = {"p6": (PINNER, 2), "p8": (P8, 3)}
MOMC = np.array([0.0, -1 / 24, 0.0, 7 / 960, 0.0, -31 / 8064, 0.0])
GROUPS = [(5, "m4", 6), (5, "m4", 7), (5, "m4", 8), (6, "m4", 7), (6, "m4", 8), (7, "m4", 8), (7, "e6", 7), (7, "e6", 8),
          (8, "e6", 8), (8, "e6", 9), (8, "m4", 9)]


def set_R(R):
    CS.R, CS.NCOL = R, R + 3
    CS.NB = R * CS.NCOL
    CS.NU_ = CS.NB + R + 1


def hc_block(K, kind):
    deg = 4 if kind == "m4" else 6
    xi = np.arange(K) + 0.5
    V = np.vstack([xi ** m for m in range(deg + 1)])
    d, *_ = np.linalg.lstsq(V, MOMC[:deg + 1], rcond=None)        # 最小ノルム
    return 1.0 + d


def combined(hc, R, Rc, sI, pair=True, st="p6"):
    """閉じ方の式（+ 補間の対の式）。未知数 = [B, H_v(1..R), H_v0 | I_c の Rc 行]。"""
    PS, L = STENCIL[st]
    W = len(PS)
    set_R(R)
    Ac, bc, _, _, x0c = CS.system(hc)
    nclo = CS.NU_
    if not pair:
        return Ac, bc, x0c, dict(nclo=nclo, R=R, Rc=0, ncol=0, st=st)
    assert Rc >= len(hc) and Rc >= R
    ncol = Rc + L + 1
    nb = Rc * ncol
    nu = nclo + nb
    idx = lambda c, v: nclo + c * ncol + v                    # noqa: E731
    hcx = np.concatenate([hc, np.ones(Rc + 10)])
    rows, rhs = [], []
    for c in range(Rc):
        for k in range(sI + 1):
            row = np.zeros(nu)
            for v in range(ncol):
                row[idx(c, v)] = float(v) ** k
            rows.append(row)
            rhs.append((c + 0.5) ** k)
    for v in range(1, ncol):
        for k in range(sI + 1):
            row = np.zeros(nu)
            for c in range(Rc):
                row[idx(c, v)] = hcx[c] * (c + 0.5) ** k
            fix = sum(PS[v - c + L] * hcx[c] * (c + 0.5) ** k for c in range(Rc, Rc + 10) if 0 <= v - c + L < W)
            if 1 <= v <= R:
                row[CS.NB + v - 1] = -float(v) ** k
                rhs.append(-fix)
            else:
                rhs.append(float(v) ** k - fix)
            rows.append(row)
    A = np.vstack([np.hstack([Ac, np.zeros((Ac.shape[0], nb))]), np.array(rows)])
    b = np.concatenate([bc, rhs])
    x0 = np.concatenate([x0c, np.zeros(nb)])
    for c in range(Rc):
        for o in range(W):
            if 0 <= c - L + o < ncol:
                x0[idx(c, c - L + o)] = PS[o]
    return A, b, x0, dict(nclo=nclo, R=R, Rc=Rc, ncol=ncol, st=st)


def unpack(x, hc, info):
    R = info["R"]
    set_R(R)
    sol = {"hc": hc, "B": x[:CS.NB].reshape(R, CS.NCOL), "hv": x[CS.NB:CS.NB + R], "hv0": float(x[CS.NB + R])}
    if info["Rc"]:
        sol["rows"] = x[info["nclo"]:].reshape(info["Rc"], info["ncol"])
        sol["st"] = info.get("st", "p6")
    return sol


def least_norm(A, b, x0):
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
    x = x0 + dx
    return x, float(np.abs(A @ x - b).max())


def lp_positive(A, b, x0, info, box=3.0):
    """重み（H_v(1..R)、H_v0 の 2 倍）の最小値を最大にする解（未知数は延長から ±box）。"""
    set_R(info["R"])
    n = A.shape[1]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    Aub, bub = [], []
    for j in range(CS.NB, CS.NB + info["R"] + 1):
        row = np.zeros(n + 1)
        row[j] = -(2.0 if j == CS.NB + info["R"] else 1.0)
        row[-1] = 1.0
        Aub.append(row)
        bub.append(0.0)
    bounds = [(x0[j] - box, x0[j] + box) for j in range(n)] + [(None, 1.0)]
    res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.hstack([A, np.zeros((A.shape[0], 1))]), b_eq=b, bounds=bounds, method="highs")
    if res.status != 0:
        return None, None
    x = res.x[:n]
    return x, float(np.abs(A @ x - b).max())


def pair_ops(n, sol):
    Rc, ncol = sol["rows"].shape
    PS, L = STENCIL[sol.get("st", "p6")]
    I = np.zeros((n, n + 1))
    for c in range(Rc, n - Rc):
        I[c, c - L:c - L + len(PS)] = PS
    for c in range(Rc):
        I[c, :ncol] = sol["rows"][c]
        I[n - 1 - c, n - np.arange(ncol)] = sol["rows"][c]
    hcf, hvf = np.ones(n), np.ones(n + 1)
    K, R = len(sol["hc"]), len(sol["hv"])
    hcf[:K], hcf[-K:] = sol["hc"], sol["hc"][::-1]
    hvf[1:R + 1], hvf[-R - 1:-1] = sol["hv"], sol["hv"][::-1]
    hvf[0] = hvf[-1] = sol["hv0"]
    return I, (I.T * hcf) / hvf[:, None], hcf, hvf


def measure(sol, n=64, sI=3):
    set_R(len(sol["hv"]))
    acc, wall, cond = CS.accuracy(n, sol)
    out = {"min_hc": float(sol["hc"].min()), "min_hv": float(min(sol["hv"].min(), 2 * sol["hv0"])), "cond": cond,
           "clo3": float(max(max(acc[k]) for k in range(4))), "clo4": float(max(acc[4]))}
    if "rows" in sol:
        h = 1.0 / n
        I, Iv, hcf, hvf = pair_ops(n, sol)
        xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
        e_end, e_in = 0.0, 0.0
        for k in range(len(STENCIL[sol.get("st", "p6")][0])):
            ec, ev = np.abs(I @ xv ** k - xc ** k), np.abs(Iv @ xc ** k - xv ** k)[1:n]
            if k <= sI:
                e_end = max(e_end, float(ec.max()), float(ev.max()))
            e_in = max(e_in, float(ec[n // 2 - 2:n // 2 + 2].max()), float(ev[n // 2 - 2:n // 2 + 2].max()))
        k4 = sI + 1
        out.update(pair_end=e_end, pair_in=e_in,
                   pair_next=float(max(np.abs(I @ xv ** k4 - xc ** k4).max(), np.abs(Iv @ xc ** k4 - xv ** k4)[1:n].max())),
                   quad6=float(abs((hcf * h * xc ** 6 * (1 - xc)).sum() - (hvf * h * xv ** 6 * (1 - xv)).sum())))
    return out


def quad_exact(K, kind, n=64):
    hc = hc_block(K, kind)
    w = np.ones(n)
    w[:K], w[-K:] = hc, hc[::-1]
    xc = (np.arange(n) + 0.5) / n
    deg = 4 if kind == "m4" else 6
    return max(abs(float((w * xc ** m).sum() / n) - 1.0 / (m + 1)) for m in range(deg + 1))


def tools():
    ok = {}
    hc5 = hc_block(5, "m4")
    A, b, x0, info = combined(hc5, 6, 0, 3, pair=False)
    x, res = least_norm(A, b, x0)
    sol = unpack(x, hc5, info)
    ref = CS.select(CS.C6.hc_block(5), "min")
    m = measure(sol)
    dref = float(max(np.abs(sol["B"] - ref["B"]).max(), np.abs(sol["hv"] - ref["hv"]).max(), abs(sol["hv0"] - ref["hv0"])))
    ok["T1"] = res <= 1e-10 and dref <= 1e-10 and m["clo3"] <= 1e-9
    print("(T1) 閉じ方だけ (5, 6)：残差 %.1e、S-min との差 %.1e、端 3 次式まで %.1e、条件数 %.2f  %s" % (res, dref, m["clo3"], m["cond"], "当たり" if ok["T1"] else "外れ"))
    q = {(K, kind): quad_exact(K, kind) for K, kind in ((5, "m4"), (6, "m4"), (7, "m4"), (8, "m4"), (7, "e6"), (8, "e6"))}
    d5 = float(np.abs(hc5 - CS.C6.hc_block(5)).max())
    ok["T2"] = all(v <= 1e-12 for v in q.values()) and d5 <= 1e-12
    print("(T2) 求積の誤差：" + "  ".join("(%d, %s) %.1e" % (K, kind, v) for (K, kind), v in q.items()) + "、K_c = 5 の G1 の重みとの差 %.1e  %s" % (d5, "当たり" if ok["T2"] else "外れ"))
    A, b, x0, info = combined(hc5, 6, 8, 2)
    x, res = least_norm(A, b, x0)
    sol = unpack(x, hc5, info)
    m = measure(sol, sI=2)
    ok["T3"] = res <= 1e-10 and m["min_hv"] > 0 and m["pair_end"] <= 1e-9 and m["pair_in"] <= 1e-7 and m["clo3"] <= 1e-9
    print("(T3) s_I = 2、(5, 6)：残差 %.1e、重みの最小 %.3f、補間の対 端 2 次式まで %.1e・内部 5 次式まで %.1e、閉じ方 端 3 次式まで %.1e、条件数 %.2f  %s"
          % (res, m["min_hv"], m["pair_end"], m["pair_in"], m["clo3"], m["cond"], "当たり" if ok["T3"] else "外れ"))
    sizes = []
    for K, kind, R in GROUPS:
        hc = hc_block(K, kind)
        A, b, x0, info = combined(hc, R, max(K, R) + 2, 3)
        x, _ = least_norm(A, b, x0)
        xl, _ = lp_positive(A, b, x0, info)
        sizes.append("(%d, %s, %d)：式 %d・未知数 %d・有限 %s" % (K, kind, R, A.shape[0], A.shape[1], bool(np.isfinite(x).all())))
    ok["T4"] = all("True" in s_ for s_ in sizes)
    print("(T4) 通し（値は出さない）：" + "  ".join(sizes) + "  %s" % ("当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))


def good(m, res):
    return (res <= 1e-10 and m["min_hc"] >= 0.1 and m["min_hv"] >= 0.1 and m["cond"] <= 10.0 and m["clo3"] <= 1e-9
            and m["pair_end"] <= 1e-9 and m["pair_in"] <= 1e-7)


def main():
    solvable, made = [], []
    for K, kind, R in GROUPS:
        hc = hc_block(K, kind)
        A, b, x0, info = combined(hc, R, max(K, R) + 2, 3)
        rank = int(np.linalg.matrix_rank(A))
        x, res = least_norm(A, b, x0)
        m = measure(unpack(x, hc, info))
        line = "(%d, %s, %d)：式 %d・未知数 %d・階数 %d ｜ 最小ノルム：残差 %.1e、H_c の最小 %.3f、H_v の最小 %.3f、条件数 %.3g、閉じ方 %.1e、対の端 %.1e・内部 %.1e" % (
            K, kind, R, A.shape[0], A.shape[1], rank, res, m["min_hc"], m["min_hv"], m["cond"], m["clo3"], m["pair_end"], m["pair_in"])
        is_good = good(m, res)
        best = ("最小ノルム", x, m) if is_good else None
        if res <= 1e-10:
            solvable.append((K, kind, R))
            if not is_good:
                xl, resl = lp_positive(A, b, x0, info)
                if xl is not None:
                    ml = measure(unpack(xl, hc, info))
                    line += " ｜ 線形計画：残差 %.1e、H_v の最小 %.3f、条件数 %.3g、閉じ方 %.1e、対の端 %.1e・内部 %.1e" % (
                        resl, ml["min_hv"], ml["cond"], ml["clo3"], ml["pair_end"], ml["pair_in"])
                    if good(ml, resl):
                        best = ("線形計画", xl, ml)
                else:
                    line += " ｜ 線形計画：解なし"
        if best:
            made.append(((K, kind, R), best, hc, info))
        print(line + ("  → 線の内（%s）" % best[0] if best else ""), flush=True)
    if made:
        (K, kind, R), (how, x, m), hc, info = min(made, key=lambda t: (t[0][0] + t[0][2], t[1][2]["cond"]))
        sol = unpack(x, hc, info)
        print("語：作れる。最も小さい塊：(K_c, 取り方, R) = (%d, %s, %d)、%s の解。条件数 %.3f、4 次式の端の誤差：閉じ方 %.2e・補間の対 %.2e、6 次式の求積の差 %.1e"
              % (K, kind, R, how, m["cond"], m["clo4"], m["pair_next"], m["quad6"]))
        np.set_printoptions(precision=10, suppress=True, linewidth=200)
        print("H_c =", sol["hc"])
        print("H_v(1..R) =", sol["hv"], " H_v0 =", sol["hv0"])
        print("線の内の組：" + "、".join("(%d, %s, %d)" % t[0] for t in made))
    elif solvable:
        print("語：式は解けるが、線を満たさない（解ける組：%s）" % "、".join("(%d, %s, %d)" % t for t in solvable))
    else:
        print("語：この範囲の塊では解けない")


# ---------------------------------------------------------------- 3 段目 ----------------------------------------------------------------
def gamma(i, k, Rc, st):
    """切り口の双線形の形（有理数で厳密）。"""
    from fractions import Fraction as F
    PS, L = STENCIL[st]
    den = 256 if st == "p6" else 2048
    Pf = [F(int(round(v * den)), den) for v in PS]
    tot = F(0)
    for v in range(1, Rc + L + 1):
        for c in range(Rc, Rc + 10):
            o = v - c + L
            if 0 <= o < len(Pf):
                tot += F(v) ** i * Pf[o] * F(2 * c + 1, 2) ** k
    return tot


def gamma_table(st, Rc):
    out = {}
    for m in range(1, 7):
        idx = [i for i in range(1, 4) if 0 <= m - i <= 3]
        vals = [gamma(i, m - i, Rc, st) for i in idx]
        for j, i in enumerate(idx):
            out[(i, m - i)] = vals[j] - vals[0]
    return out


def hc_family(K):
    from scipy.linalg import null_space
    xi = np.arange(K) + 0.5
    V = np.vstack([xi ** m for m in range(5)])
    return hc_block(K, "m4"), null_space(V)


def optimise(K, R, sI, st, Rc=None):
    """H_c の自由なモーメントの向き t を動かして、全体の式の最小二乗の残差を最小にする。"""
    from scipy.optimize import least_squares
    base, N = hc_family(K)
    Rc = Rc or max(K, R) + 3

    def resid(t):
        hc = base + N @ t
        A, b, x0, _ = combined(hc, R, Rc, sI, st=st)
        dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
        return A @ (x0 + dx) - b

    t = np.zeros(N.shape[1])
    if N.shape[1]:
        t = least_squares(resid, t, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400).x
    hc = base + N @ t
    A, b, x0, info = combined(hc, R, Rc, sI, st=st)
    x, res = least_norm(A, b, x0)
    return hc, A, b, x0, info, x, res, t


def tools8():
    from fractions import Fraction as F
    ok = {}
    g6 = {Rc: gamma_table("p6", Rc) for Rc in (8, 10)}
    g8 = gamma_table("p8", 10)
    ok["T5"] = (all(g6[Rc][(3, 2)] == F(-15, 128) and all(v == 0 for key, v in g6[Rc].items() if key != (3, 2)) for Rc in (8, 10))
                and all(v == 0 for v in g8.values()))
    print("(T5) γ の差：6 点 γ(3,2) − γ(2,3) = %s（Rc = 8）・%s（Rc = 10）、ほかは全て 0：%s。8 点は全て 0：%s  %s"
          % (g6[8][(3, 2)], g6[10][(3, 2)], all(v == 0 for key, v in g6[8].items() if key != (3, 2)), all(v == 0 for v in g8.values()), "当たり" if ok["T5"] else "外れ"))
    r = []
    for K, kind, R in ((7, "e6", 8), (5, "m4", 6)):
        hc = hc_block(K, kind)
        A, b, x0, _ = combined(hc, R, max(K, R) + 2, 3, st="p6")
        r.append(least_norm(A, b, x0)[1])
    ok["T6"] = ("%.1e" % r[0] == "3.4e-05") and ("%.1e" % r[1] == "1.7e-02")
    print("(T6) 2 段目の値の再現（6 点）：(7, e6, 8) %.1e、(5, m4, 6) %.1e  %s" % (r[0], r[1], "当たり" if ok["T6"] else "外れ"))
    hc5 = hc_block(5, "m4")
    A, b, x0, info = combined(hc5, 6, 9, 2, st="p8")
    x, res = least_norm(A, b, x0)
    m = measure(unpack(x, hc5, info), sI=2)
    ok["T7"] = res <= 1e-10 and m["min_hv"] > 0 and m["pair_end"] <= 1e-9 and m["pair_in"] <= 1e-7
    print("(T7) 8 点、s_I = 2、(5, 6)：残差 %.1e、重みの最小 %.3f、対の端 2 次式まで %.1e・内部 7 次式まで %.1e、条件数 %.2f  %s"
          % (res, m["min_hv"], m["pair_end"], m["pair_in"], m["cond"], "当たり" if ok["T7"] else "外れ"))
    hc, A, b, x0, info, x, res, t = optimise(7, 8, 2, "p6", Rc=10)
    ok["T8"] = res <= 1e-10 and bool(np.isfinite(x).all())
    print("(T8) t を動かす道具（s_I = 2、6 点、(7, 8)）：残差 %.1e、|t| = %.1e  %s" % (res, float(np.linalg.norm(t)), "当たり" if ok["T8"] else "外れ"))
    print("道具の行（3 段目）：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))


GROUPS8 = [(7, 8), (7, 9), (8, 9), (8, 10), (9, 10)]


def main8():
    made, solv = [], []
    for st in ("p6", "p8"):
        print("内部の補間：%s" % ("6 点（5 次式まで正確）" if st == "p6" else "8 点（7 次式まで正確）"))
        for K, R in GROUPS8:
            hc, A, b, x0, info, x, res, t = optimise(K, R, 3, st)
            m = measure(unpack(x, hc, info))
            line = "  (K_c, R) = (%d, %d)：残差 %.1e、|t| = %.2e、H_c の最小 %.3f、H_v の最小 %.3f、条件数 %.3g、閉じ方 %.1e、対の端 %.1e・内部 %.1e" % (
                K, R, res, float(np.linalg.norm(t)), m["min_hc"], m["min_hv"], m["cond"], m["clo3"], m["pair_end"], m["pair_in"])
            best = ("最小ノルム", x, m) if good(m, res) else None
            if res <= 1e-10 and st == "p8":
                solv.append((K, R))
                if not best and m["min_hc"] >= 0.1:
                    xl, resl = lp_positive(A, b, x0, info)
                    if xl is not None:
                        ml = measure(unpack(xl, hc, info))
                        line += " ｜ 線形計画：残差 %.1e、H_v の最小 %.3f、条件数 %.3g、対の端 %.1e" % (resl, ml["min_hv"], ml["cond"], ml["pair_end"])
                        if good(ml, resl):
                            best = ("線形計画", xl, ml)
            if best and st == "p8":
                made.append(((K, R), best, hc, info))
            print(line + ("  → 線の内（%s）" % best[0] if best else ""), flush=True)
    if made:
        (K, R), (how, x, m), hc, info = min(made, key=lambda q: (q[0][0] + q[0][1], q[1][2]["cond"]))
        sol = unpack(x, hc, info)
        print("語：8 点の内部の補間なら作れる。最も小さい塊：(K_c, R) = (%d, %d)、%s の解。条件数 %.3f、4 次式の端の誤差：閉じ方 %.2e・補間の対 %.2e"
              % (K, R, how, m["cond"], m["clo4"], m["pair_next"]))
        np.set_printoptions(precision=10, suppress=True, linewidth=200)
        print("H_c =", sol["hc"])
        print("H_v(1..R) =", sol["hv"], " H_v0 =", sol["hv0"])
        print("線の内の組：" + "、".join("(%d, %d)" % q[0] for q in made))
    elif solv:
        print("語：8 点の内部の補間で、式は解けるが、線を満たさない（解ける組：%s）" % "、".join("(%d, %d)" % q for q in solv))
    else:
        print("語：8 点の内部の補間でも、この範囲の塊では解けない")


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--tools8" in sys.argv:
        tools8()
    elif "--stage3" in sys.argv:
        main8()
    else:
        main()


def record3():
    """記録（見込み無し。3 段目の結果の後に足した）：最も小さい塊 (7, 8)・8 点の解の、行の大きさと、なめらかな関数に対する端の誤差の次数。"""
    hc, A, b, x0, info, x, res, t = optimise(7, 8, 3, "p8")
    sol = unpack(x, hc, info)
    f, df = (lambda y: np.exp(np.sin(2.0 * y + 0.3))), (lambda y: 2.0 * np.cos(2.0 * y + 0.3) * np.exp(np.sin(2.0 * y + 0.3)))
    out = {}
    for n in (64, 128, 256):
        h = 1.0 / n
        set_R(8)
        O = CS.build(n, sol)
        I, Iv, hcf, hvf = pair_ops(n, sol)
        xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
        out[n] = (float(np.abs(I @ f(xv) - f(xc))[:12].max()), float(np.abs(Iv @ f(xc) - f(xv))[1:13].max()),
                  float(np.abs(O["D"] @ f(xv) - df(xc))[:12].max()), float(np.abs(O["Gy"] @ f(xc) - df(xv[1:n]))[:12].max()),
                  float(np.abs(I @ f(xv) - f(xc))[n // 2 - 4:n // 2 + 4].max()),
                  float(np.abs((hcf * h * xc ** 6).sum() - (hvf * h * xv ** 6).sum())), float(np.abs((hcf * h * xc ** 5).sum() - (hvf * h * xv ** 5).sum())))
    print("記録：(K_c, R) = (7, 8)、8 点の内部。残差 %.1e、補間の壁の側の行の成分の最大 %.2f、B の成分の最大 %.2f" % (res, float(np.abs(sol["rows"]).max()), float(np.abs(sol["B"]).max())))
    for n in (64, 128, 256):
        print("  N = %3d：端の誤差 I_c %.2e  I_v %.2e  D %.2e  G %.2e ｜ 内部の I_c %.2e ｜ 求積の差（H_c − H_v、両端）6 次式 %.1e・5 次式 %.1e" % ((n,) + out[n]))
    od = lambda j: "・".join("%.2f" % np.log2(out[n][j] / out[2 * n][j]) for n in (64, 128))   # noqa: E731
    print("  端の誤差の次数（64 → 128 → 256）：I_c %s、I_v %s、D %s、G %s" % (od(0), od(1), od(2), od(3)))
    skew = float(np.abs((I.T * hcf) - (Iv * hvf[:, None])).max())
    print("  随伴の関係 I_c^T H_c − H_v I_v の最大 = %.1e" % skew)


if "--record3" in sys.argv:
    record3()
