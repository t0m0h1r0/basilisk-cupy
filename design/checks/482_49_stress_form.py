"""#482 順 49：純相の内部の、高次の粘性の応力の形 div(μ(∇u + ∇uᵀ))（粘度が場所で変わる場合を含む）。G1 の対だけで書く。門つき（`_template.entry`）。
土台：成立した G1 の作用素（`prototypes/g1/compact_y.py` の `build`：`D = (Δ T)/(H_c h)`、`G = −H_v⁻¹ Dᵀ H_c`：同ファイルの 5〜6 行、48〜52 行）と、粘着壁の閉じ方
（`design/268_g1_wall_closure.md` の 8.1 節：`τ = −H_v⁻¹ D_vcᵀ H_c u + H_v⁻¹(e_N g_N − e_0 g_0)`）、この台本の中の導出。界面をまたぐ形（順 8・G5）は扱わない。

定式化（頭の注に固定する式。2 次元。u：(x の頂点, y の中心)、v：(x の中心, y の頂点)。壁は 4 辺・粘着）
  歪み E(u, v) = (e_xx, e_yy, e_xy)：
    e_xx = D_x u（セル中心）、 e_yy = D_y v（セル中心）、 e_xy = ½(G_y u + G_x v)（角 = x の頂点・y の頂点。壁の頂点の行は、8.1 節の形：壁の値 0 では G の全ての行）
  **どの微分も、G1 の 1 次元の対をその向きに当てるだけで、補間は要らない。**
  重み：W_cc = H_c ⊗ H_c（法線の応力）、W_vv = H_v ⊗ H_v（ずりの応力。壁の頂点を含む）、速度の重み H = (H_v ⊗ H_c, H_c ⊗ H_v)。
  粘性の作用素：**L = −H⁻¹ Eᵀ (2μ W) E**（μ はセル中心と角での値。正であれば、どう作ってもよい）。成分で書くと
    L_u = G_x(2μ D_x u) + D_y(μ(G_y u + G_x v))、 L_v = D_x(μ(G_y u + G_x v)) + G_y(2μ D_y v)（D・G の随伴の関係から）。
  【証】(1) H L は対称・半負定値：(w, L w)_H = −Σ 2μ W |E w|² ≤ 0。粘着壁では零空間が自明（負定値）。
        (2) 一様な粘度では L = ラプラシアンの形 + G(D·w)（向きの違う作用素は可換：テンソル積）。発散 0 の場では、ラプラシアンの形に一致。
        (3) 剛体の回転 (−(y − ½), x − ½) の歪みは、全ての点（壁の閉じ方の行を含む）で 0（D・G が 1 次式に厳密）。応力が対称（τ_xy を 1 つの値で両方の式に使う）なので、
            粘性の力の全トルクは、壁の応力の分だけ：内部では角運動量を作らない。
        (4) 次数は、対の次数（内部 6 次、全体は端の次数 + 1 = 4）。粘度が変わっても、点の値を使う限り、次数は落ちない。

2 段の実行
  1 段目 `--tools`
    (T1) 壁の頂点を含む D・G の復元（D 1 = 0、D x = 1 から壁の列を決める）：復元した物から作った D G が、`build` の `Lu` に一致（1e-10）。
    (T2) (1)：H L の対称（相対 1e-12）と、最大の固有値 < 0（粘度：一様、滑らかに 0.5〜1.5、10 倍の幅。N = 16）。
    (T3) (2)：一様な粘度で、L − ラプラシアンの形 − G D が 0（相対 1e-10）。
    (T4) (3)：剛体の回転の歪み（壁の値を与えた形）が 0（1e-9）。
    (S1 感度) 対称の破れが見える事：v の式で使うずりの応力の粘度だけを 1 % 変える（応力が対称でなくなる）と、H L の対称のずれが 1e-4 以上になる。
    (T5) 通し（値は出さない）：読む行を N = 16 で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。1 秒未満）
    (T1) 復元した D・G から作った D G と `build` の Lu の差（相対）3.9e-15  当たり
    (T2) H L の対称のずれ（相対）1.1e-16、最大の固有値 -22.504  当たり
    (T3) 一様な粘度：L −（ラプラシアンの形 + G D）の差（相対）1.4e-15  当たり
    (T4) 剛体の回転：∂_y u + 1、∂_x v − 1、e_xx の最大 7.1e-15（歪み e_xy = ½(∂_y u + ∂_x v) = 0）  当たり
    (S1 感度) v の式の側のずりの粘度だけを 1 % 変えた時の、対称のずれ（相対）1.2e-03  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (S1 感度) 当たり  (T5) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット cd48a1f より後、実行より前に固定。線は動かさない）
    粘度 3 通り（一様／滑らかに 0.5〜1.5／0.1〜10）、N = 16・24・32・48、粘着壁（4 辺）、対称性のない場。
    (P1) (L − I) w = f を解いた最大の誤差の傾き（24 → 48）が、3 通りとも [3.4, 4.6]（全体は「端の次数 + 1」。粘度が変わっても落ちない）。
    (P2) L を厳密な場に当てた時の、領域の中央の半分での打ち切りの最大の傾き（24 → 48）が、3 通りとも 4.5 以上（内部は対の次数）。
    読み方：P1・P2 が当たり → 「応力の形は、G1 の対だけで、対称・非正・回転の歪み 0 を構造で持ち、次数は対の次数のまま（粘度が場所で変わっても）」。外れ → 外れた行を事実として書く。

  2 段目の実行の記録（3f6e79f の後。門を通して流した。15 秒）
    (粘度 一様) 解の誤差 1.408e-04・3.027e-05・9.885e-06・2.006e-06（傾き 24 → 48：3.92、16 → 32：3.83）｜ 中央の打ち切り 2.885e-02・1.261e-02・2.569e-03・2.666e-07（傾き 24 → 48：15.53）
    (粘度 0.5〜1.5) 解の誤差 1.593e-04・3.117e-05・1.023e-05・2.068e-06（傾き 24 → 48：3.91、16 → 32：3.96）｜ 中央の打ち切り 2.886e-02・1.046e-02・2.071e-03・2.207e-07（傾き 24 → 48：15.53）
    (粘度 0.1〜10) 解の誤差 3.268e-04・3.597e-05・1.139e-05・2.038e-06（傾き 24 → 48：4.14、16 → 32：4.84）｜ 中央の打ち切り 1.843e-01・2.255e-02・3.055e-03・7.915e-07（傾き 24 → 48：14.80）
    まとめ：(P1) 当たり  (P2) 当たり
    (P1) 当たり（3.92・3.91・4.14）。(P2) は線（4.5 以上）の上では当たりだが、**傾き 15 は次数ではない**：N = 16〜32 では、中央の半分が、壁の閉じ方の行（壁から 6 行）とその影響の中に在り、
         打ち切りが 3e-3〜3e-2。N = 48 で初めて 2.7e-07〜7.9e-07 に下がる。**内部の次数は、この読みでは読めていない**（D が、格子の大きさと閉じ方の幅を見積もらずに線を置いた）。

  3 段目（`--interior`。門を通る）の見込み（上の記録のコミットより後、実行より前に固定）
    内部の打ち切りだけを、大きい格子で読む（解かない。L を厳密な場に当てるだけ）：N = 48・64・96・128、領域の中央の半分。
    (P2b) 傾き（64 → 128）が、粘度 3 通りとも 5.0 以上（対の内部の次数は 6）。N = 48 の値は既に見ている（2.7e-07〜7.9e-07）。64 以上は見ていない。

  3 段目の実行の記録（4ff28ac の後。門を通して流した。30 秒）
    (粘度 一様) 中央の打ち切り 2.666e-07・1.091e-10・2.038e-11・3.111e-11（傾き 64 → 128：1.81、48 → 96：13.68）
    (粘度 0.5〜1.5) 中央の打ち切り 2.207e-07・4.110e-10・5.884e-11・5.022e-11（傾き 64 → 128：3.03、48 → 96：11.87）
    (粘度 0.1〜10) 中央の打ち切り 7.915e-07・1.399e-07・1.238e-08・2.327e-09（傾き 64 → 128：5.91、48 → 96：6.00）
    まとめ：(P2b) 外れ
    (P2b) 外れ：粘度が一様・0.5〜1.5 の 2 通りは、N = 64 以上で打ち切りが丸めの床（2e-11〜4e-10）に着き、傾きが読めない（1.81・3.03）。
          粘度 0.1〜10 は、床より上（1.4e-07 → 2.3e-09）で、傾き 5.91（64 → 128）・6.00（48 → 96）：内部は 6 次。
          事実：内部の 6 次が読めたのは、3 通りのうち 1 通り（粘度の変化が大きく、打ち切りが床より上の物）。ほかの 2 通りは「読めない（丸めの床）」。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

from prototypes.g1 import compact_y  # noqa: E402


def ops1(n):
    B = compact_y.build(n)
    h = 1.0 / n
    xv = np.arange(n + 1) * h
    Dint = B["Dy"]
    Dfull = np.zeros((n, n + 1))
    Dfull[:, 1:n] = Dint
    Dfull[:, n] = 1.0 - Dint @ xv[1:n]                                 # D x = 1
    Dfull[:, 0] = -Dint.sum(1) - Dfull[:, n]                           # D 1 = 0
    Hc, Hv = B["Hc"], B["Hv"]
    Gfull = -(Dfull.T * Hc) / Hv[:, None]                              # 壁の値 0 の時の、全ての頂点の勾配（8.1 節の τ）
    return {"h": h, "Hc": Hc, "Hv": Hv, "Dfull": Dfull, "Gfull": Gfull, "Dint": Dint, "Gint": B["Gy"], "Lu": B["Lu"], "Lv": B["Lv"]}


def mu_fields(n, kind):
    h = 1.0 / n
    xc, xv = (np.arange(n) + 0.5) * h, np.arange(n + 1) * h

    def f(x, y):
        if kind == "const":
            return np.ones_like(x * y)
        if kind == "smooth":
            return 1.0 + 0.5 * np.sin(2.0 * x + 3.0 * y)
        return 10.0 ** (np.sin(2.0 * x + 3.0 * y))                     # 0.1〜10
    Xc, Yc = np.meshgrid(xc, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xv, xv, indexing="ij")
    return f(Xc, Yc).ravel(), f(Xv, Yv).ravel()


def build2(n, kind, asym=0.0):
    """E・重み・L（疎行列）。未知数：u（(N − 1) × N）、v（N × (N − 1)）。asym：v の式の側のずりの粘度だけを (1 + asym) 倍する（感度の行）。"""
    o = ops1(n)
    Ic, Iv = sp.identity(n), sp.identity(n + 1)
    P = sp.csr_matrix(np.eye(n + 1)[:, 1:n])                            # 内部の頂点 → 全ての頂点
    Dx_u = sp.kron(sp.csr_matrix(o["Dint"]), Ic)                        # e_xx：u → (中心, 中心)
    Dy_v = sp.kron(Ic, sp.csr_matrix(o["Dint"]))                        # e_yy
    Gy_u = sp.kron(P, sp.csr_matrix(o["Gfull"]))                        # ∂_y u：(内部の x の頂点 → 全ての x の頂点) ⊗ (y の中心 → 全ての y の頂点)
    Gx_v = sp.kron(sp.csr_matrix(o["Gfull"]), P)                        # ∂_x v
    nu, nv = (n - 1) * n, n * (n - 1)
    Z = lambda a, b: sp.csr_matrix((a, b))                              # noqa: E731
    E = sp.vstack([sp.hstack([Dx_u, Z(n * n, nv)]), sp.hstack([Z(n * n, nu), Dy_v]), 0.5 * sp.hstack([Gy_u, Gx_v])]).tocsr()
    mu_c, mu_v = mu_fields(n, kind)
    Wcc, Wvv = np.kron(o["Hc"], o["Hc"]), np.kron(o["Hv"], o["Hv"])
    wE = np.concatenate([2 * mu_c * Wcc, 2 * mu_c * Wcc, 2 * 2 * mu_v * Wvv])     # ずりは τ_xy・τ_yx の 2 つ分
    H = np.concatenate([np.kron(o["Hv"][1:n], o["Hc"]), np.kron(o["Hc"], o["Hv"][1:n])])
    K = (E.T @ sp.diags(wE) @ E).tocsr()                                 # = −H L
    if asym:
        Ev = sp.hstack([Z((n + 1) ** 2, nu), Gx_v]).tocsr()
        Eu = sp.hstack([Gy_u, Z((n + 1) ** 2, nv)]).tocsr()
        # v の式（行）の側だけ、ずりの粘度を変える：K に、(∂_x v の試験関数) × μ′ × (ずりの歪み) の差を足す
        K = K + (Ev.T @ sp.diags(2 * asym * mu_v * Wvv) @ (0.5 * (Eu + Ev) * 2)).tocsr() * 0.5
    return {"o": o, "E": E, "wE": wE, "H": H, "K": K, "nu": nu, "nv": nv, "mu": (mu_c, mu_v)}


def exact_fields(n, kind):
    """粘着壁（4 辺で u = v = 0）を満たす、対称性のない場と、f = div(μ(∇w + ∇wᵀ)) − w（記号の計算）。"""
    import sympy as sy
    x, y = sy.symbols("x y")
    u = x * (1 - x) * sy.exp(x) * y * (1 - y) * sy.exp(2 * y)
    v = x * (1 - x) * sy.exp(-x) * y * (1 - y) * (1 + y)
    mu = {"const": sy.Integer(1), "smooth": 1 + sy.Rational(1, 2) * sy.sin(2 * x + 3 * y), "wide": 10 ** sy.sin(2 * x + 3 * y)}[kind]
    txx, tyy, txy = 2 * mu * sy.diff(u, x), 2 * mu * sy.diff(v, y), mu * (sy.diff(u, y) + sy.diff(v, x))
    fu = sy.diff(txx, x) + sy.diff(txy, y)
    fv = sy.diff(txy, x) + sy.diff(tyy, y)
    L = [sy.lambdify((x, y), e, "numpy") for e in (u, v, fu, fv)]
    h = 1.0 / n
    xc, xv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    Xu, Yu = np.meshgrid(xv, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, xv, indexing="ij")
    w = np.concatenate([L[0](Xu, Yu).ravel(), L[1](Xv, Yv).ravel()])
    Lw = np.concatenate([L[2](Xu, Yu).ravel(), L[3](Xv, Yv).ravel()])
    far = np.concatenate([((np.abs(Xu - 0.5) <= 0.25) & (np.abs(Yu - 0.5) <= 0.25)).ravel(), ((np.abs(Xv - 0.5) <= 0.25) & (np.abs(Yv - 0.5) <= 0.25)).ravel()])
    return w, Lw, far


def bvp(n, kind):
    """(L − I) w = f を解いた最大の誤差と、L を厳密な場に当てた時の、内部（中央の半分）の打ち切りの最大。"""
    b = build2(n, kind)
    w, Lw, far = exact_fields(n, kind)
    Hd = sp.diags(b["H"])
    A = (-b["K"] - Hd).tocsc()                                           # H (L − I)
    num = spl.spsolve(A, b["H"] * (Lw - w))
    trunc = (-(b["K"] @ w)) / b["H"] - Lw
    return float(np.abs(num - w).max()), float(np.abs(trunc[far]).max())


def tools():
    ok = {}
    w1 = 0.0
    for n in (16, 32):
        o = ops1(n)
        w1 = max(w1, float(np.abs(o["Dfull"] @ o["Gfull"] - o["Lu"]).max() / np.abs(o["Lu"]).max()))
    ok["T1"] = w1 <= 1e-10
    print("(T1) 復元した D・G から作った D G と `build` の Lu の差（相対）%.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    w2, ev = 0.0, -1e30
    for kind in ("const", "smooth", "wide"):
        b = build2(16, kind)
        Kd = b["K"].toarray()
        w2 = max(w2, float(np.abs(Kd - Kd.T).max() / np.abs(Kd).max()))
        s = 1.0 / np.sqrt(b["H"])
        ev = max(ev, float(np.linalg.eigvalsh(-(s[:, None] * 0.5 * (Kd + Kd.T) * s[None, :])).max()))
    ok["T2"] = w2 <= 1e-12 and ev < 0.0
    print("(T2) H L の対称のずれ（相対）%.1e、最大の固有値 %.3f  %s" % (w2, ev, "当たり" if ok["T2"] else "外れ"))
    n = 16
    b = build2(n, "const")
    o = b["o"]
    Ic = np.eye(n)
    Lap_u = np.kron(o["Lv"], Ic) + np.kron(np.eye(n - 1), o["Lu"])         # x：G D（内部の頂点）、y：D G（粘着壁）
    Lap_v = np.kron(o["Lu"], np.eye(n - 1)) + np.kron(Ic, o["Lv"])
    Dv = np.hstack([np.kron(o["Dint"], Ic), np.kron(Ic, o["Dint"])])
    Gr = np.vstack([np.kron(o["Gint"], Ic), np.kron(Ic, o["Gint"])])
    Lst = -(b["K"].toarray()) / b["H"][:, None]
    Lref = np.block([[Lap_u, np.zeros((b["nu"], b["nv"]))], [np.zeros((b["nv"], b["nu"])), Lap_v]]) + Gr @ Dv
    w3 = float(np.abs(Lst - Lref).max() / np.abs(Lref).max())
    ok["T3"] = w3 <= 1e-10
    print("(T3) 一様な粘度：L −（ラプラシアンの形 + G D）の差（相対）%.1e  %s" % (w3, "当たり" if ok["T3"] else "外れ"))
    h = o["h"]
    xc, xv = (np.arange(n) + 0.5) * h, np.arange(n + 1) * h
    # 剛体の回転 u = −(y − ½)、v = x − ½。壁の値を与えた形：τ = G_full u + H_v⁻¹(e_N g_N − e_0 g_0)
    def grad_full(vals_c, g0, gN):                                       # 中心の値（1 次元）→ 全ての頂点の勾配
        t = o["Gfull"] @ vals_c
        t[0] -= g0 / o["Hv"][0]
        t[-1] += gN / o["Hv"][-1]
        return t
    dudy = grad_full(-(xc - 0.5), 0.5, -0.5)                              # u = −(y − ½)：壁 y = 0 で ½、y = 1 で −½
    dvdx = grad_full(xc - 0.5, -0.5, 0.5)
    exx = o["Dfull"] @ np.ones(n + 1)                                     # u は x に依らない：D_x（定数）
    w4 = max(float(np.abs(dudy + 1.0).max()), float(np.abs(dvdx - 1.0).max()), float(np.abs(exx).max()))
    ok["T4"] = w4 <= 1e-9
    print("(T4) 剛体の回転：∂_y u + 1、∂_x v − 1、e_xx の最大 %.1e（歪み e_xy = ½(∂_y u + ∂_x v) = 0）  %s" % (w4, "当たり" if ok["T4"] else "外れ"))
    Ka = build2(16, "smooth", asym=0.01)["K"].toarray()
    s1 = float(np.abs(Ka - Ka.T).max() / np.abs(Ka).max())
    ok["S1 感度"] = s1 >= 1e-4
    print("(S1 感度) v の式の側のずりの粘度だけを 1 %% 変えた時の、対称のずれ（相対）%.1e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    e, t = bvp(16, "smooth")
    ok["T5"] = math.isfinite(e) and math.isfinite(t)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (ok["T5"], "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    res = {"P1": True, "P2": True}
    Ns = (16, 24, 32, 48)
    for kind, name in (("const", "一様"), ("smooth", "0.5〜1.5"), ("wide", "0.1〜10")):
        r = [bvp(n, kind) for n in Ns]
        e, t = [x[0] for x in r], [x[1] for x in r]
        s1 = math.log(e[1] / e[3]) / math.log(2.0)
        s2 = math.log(t[1] / t[3]) / math.log(2.0)
        res["P1"] = res["P1"] and (3.4 <= s1 <= 4.6)
        res["P2"] = res["P2"] and (s2 >= 4.5)
        print("(粘度 %s) 解の誤差 %s（傾き 24 → 48：%.2f、16 → 32：%.2f）｜ 中央の打ち切り %s（傾き 24 → 48：%.2f）" % (
            name, "・".join("%.3e" % x for x in e), s1, math.log2(e[0] / e[2]), "・".join("%.3e" % x for x in t), s2))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in res.items()))


def interior():
    res = {"P2b": True}
    Ns = (48, 64, 96, 128)
    for kind, name in (("const", "一様"), ("smooth", "0.5〜1.5"), ("wide", "0.1〜10")):
        t = []
        for n in Ns:
            b = build2(n, kind)
            w, Lw, far = exact_fields(n, kind)
            t.append(float(np.abs(((-(b["K"] @ w)) / b["H"] - Lw)[far]).max()))
        sl = math.log2(t[1] / t[3])
        res["P2b"] = res["P2b"] and sl >= 5.0
        print("(粘度 %s) 中央の打ち切り %s（傾き 64 → 128：%.2f、48 → 96：%.2f）" % (name, "・".join("%.3e" % x for x in t), sl, math.log2(t[0] / t[2])))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, interior if "--interior" in sys.argv else main)
