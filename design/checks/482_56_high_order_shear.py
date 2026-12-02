"""#482 順 56：高次の内部の移流での、局所の線形安定（順 50 の残りの (i)）。門つき（`_template.entry2`）。
土台：連続の式（非粘性・非圧縮、x に依らないずり流れ U = (sin βy, 0) のまわりの線形化）、成立した G1 の対の内部の式、この台本の中の導出。**周期の箱だけ。壁つきは扱わない。D の小さい模型。**

模型（順 50 の `482_50_staggered_shear.py` の、作用素を高次に替えた物。前の台本は読み込まない）
  x：格子のモード θ ごと。G1 の x の対の記号 ŝ(θ) = 2i sin(θ/2)/(h (1 − (1 − cos θ)/12))（`prototypes/g1/periodic.py` の頭の注：`A = I + delta^2/24`、発散 `D0 T`、`T = A^{-1}`）。
  y：周期の格子の行列。G1 の y の対の内部の式：`D_vc = Δ A⁻¹/h`、A は巡回で行が (−17, 308, 5178, 308, −17)/5760（`prototypes/g1/compact_y.py` の 5 行）、`D_cv = −D_vcᵀ`。
  補間：陽的な 6 点 (3, −25, 150, 150, −25, 3)/256（順 3 の設計 `design/482_3_ns_advection.md` の 2.5 節：PR #484。未監修の設計の「形」だけを使う）、`I_v = I_cᵀ`。
        x の記号は ĉ(θ) = (150 cos(θ/2) − 25 cos(3θ/2) + 3 cos(5θ/2))/128。
  移流の形：順 3 の**歪対称の分けた形** `N(φ) = ½[D(F ⊙ Iφ) + I*(F ⊙ Dφ)]`（同 2.1 節）。基の流れ U_c(y)（y の中心）のまわりの線形化（揺らぎ u：y の中心、v：y の頂点）：
      u の式：(3/2) ŝ ĉ U_c ⊙ u + ½ ĉ [D_vc(v ⊙ I_v U_c) + I_c(v ⊙ D_cv U_c)]、 v の式：ŝ ĉ (I_v U_c) ⊙ v、 連続の式：ŝ u + D_vc v = 0。
  読む量：発散 0 の部分空間の上の作用素 L = −Qᴴ N Q の固有値の実部の最大と、時間発展の率 ln‖exp(T L)‖/T（T = 20・40）。

導出（頭の注に固定する式）
  (R′) **歪対称の分けた形は、発散と同じ差分 D と、1 つの補間の対 I だけで組まれているので、x のモード θ ごとに N(θ) = ĉ(θ) · N_m(α̂)**（N_m：補間を 1 に、x の微分を全て ŝ にした物。α̂ = |ŝ(θ)|）。
       【証：u の式の x の括弧は ½[ŝ(2U ĉu) + ĉ(U ŝu)]、y の括弧と v の式は、運ぶ速度か運ばれる値の x の補間を 1 つずつ含む。どの項にも ĉ が 1 つ、x の微分は ŝ だけ】
       ⇒ 順 50 の (R) と同じ帰着：格子のモードは、波数 α̂(θ) の、y だけ離散の問題（時間の尺度が ĉ(θ) 倍）に落ちる。α̂ が θ について単調で、ĉ ≥ 0 なら、不安定な帯に折り返さない。
  (R′) が成り立つのは「移流の差分 = 発散の差分 × 補間」の形だから。移流の項に、発散と別の差分（同じ点の上の中心差分など）を使う形では成り立たない（下の対照）。

1 段目 `--tools`
  (T1) 参照（連続の Rayleigh の問題、Fourier–Galerkin）：K = 40 と 80 の差 1e-8 以下。
  (T2) 答えの分かっている行：不安定な箱（α = β/2）の成長率の相対の誤差が、N_y = 16 → 32 → 64 で、傾き 3.5 以上（2 つとも）で減り、N_y = 64 で 1e-4 以下（丸めの床 1e-9 より上の間）。
  (T3) 記号：α̂(θ) が (0, π] で単調に増える、ĉ(θ) ≥ 0。(R′) の恒等式 N − ĉ N_m = 0（相対 1e-12）。発散 0 の基底 ‖D Q‖ ≤ 1e-10。y の作用素の次数（sin に当てた誤差の傾き：D_vc 5.5 以上、I_c 5.5 以上）。
  (S1 感度) 成長が在る時に、時間発展の読みがそれを見る事：不安定な箱で、率（T = 40）が固有値の実部の最大の [0.9, 1.3] 倍、T = 20 との比が 0.85 以上。
  (T4) 通し（値は出さない）。

実行の記録（見込みと線のコミット c94cff2 を push した後。門 `entry2` を通して。どちらも 1 秒未満）
  1 段目
    (T1) 参照の成長率（α = β/2）1.64147738（K = 40 と 80 の差 3.6e-15）  当たり
    (T2) 不安定な箱：成長率の相対の誤差 3.35e-04・3.74e-06・6.32e-08（傾き 6.48・5.89）  当たり
    (T3) α̂ の単調 True、ĉ ≥ 0 True、(R′) と基底の食い違い 2.5e-16、次数 D_vc 5.97・I_c 5.95  当たり
    (S1 感度) 不安定な箱：固有値の実部の最大 1.64148、時間発展の率（T = 20・40）1.66100・1.65124  当たり
    (T4) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (S1 感度) 当たり  (T4) 当たり
  2 段目
    (安定な箱、N_y = 32) 歪対称の分けた形：固有値の実部の最大 3.95e-14（θ = 1.963）｜ 時間発展の率の最大：T = 40 で 3.4481e-02、同じモードの T = 20 で 9.1321e-02（θ = 0.393）
    対照（運ぶ項の差分を、発散と別の中心差分に替えた形。記録だけ）：固有値の実部の最大 3.553e-14（θ = 1.178）
    (安定な箱、N_y = 64) 歪対称の分けた形：固有値の実部の最大 2.15e-13（θ = 1.767）｜ 時間発展の率の最大：T = 40 で 5.8780e-02、同じモードの T = 20 で 1.1429e-01（θ = 0.196）
    対照（運ぶ項の差分を、発散と別の中心差分に替えた形。記録だけ）：固有値の実部の最大 9.948e-14（θ = 2.356）
    まとめ：(N1) 当たり
  (N1) 当たり。固有値の実部の最大は丸め（4.0e-14・2.2e-13）。時間発展の率は T = 20 → 40 で 0.091 → 0.034、0.114 → 0.059（半分：指数の成長ではない）。
  対照（運ぶ項の差分を、発散と別の中心差分に替えた形）も、この箱では中立だった（3.6e-14・9.9e-14）：**「移流の差分 = 発散の差分 × 補間」の関係は、中立である事の十分な条件で、必要な条件とは言えない。**
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import expm, null_space  # noqa: E402

BETA = 2.0 * math.pi

PRED = {
    "N1": {"線": "安定な箱（L_x = 1/2：最小の波数 α_min = 2β）、N_y = 32・64、全ての x の格子のモード：歪対称の分けた形の固有値の実部の最大が 1e-6 以下。"
                 "時間発展の率は、どのモードでも「T = 40 の値 ≤ 0.75 ×（T = 20 の値）」か「T = 40 の値 ≤ 1e-3」",
           "見積もり": "導出 (R′) と、α̂(θ) の単調（道具の行 T3）から、格子のモードは連続の問題で中立な波数（α̂ ≥ 0.97 α_min）に落ちる。"
                    "y だけ離散の問題が中立である事は、2 次の MAC では確かめた（482_50 の記録：実部の最大 1.8e-14・7.1e-14、率 0.075 → 0.036）。高次の y の作用素でも同じ、と見込む"},
}


def rayleigh_reference(alpha, K=80):
    n = np.arange(-K, K + 1)
    k2 = (n * BETA) ** 2 + alpha**2
    m = n.size
    Mx = np.zeros((m, m), complex)
    g = BETA**2 - k2
    for j in range(m):
        if j + 1 < m:
            Mx[j + 1, j] += g[j] / (2j)
        if j - 1 >= 0:
            Mx[j - 1, j] -= g[j] / (2j)
    c = np.linalg.eigvals(Mx / (-k2)[:, None])
    return float(alpha * c.imag.max())


def s_hat(theta, h):
    return 2j * math.sin(0.5 * theta) / (h * (1.0 - (1.0 - math.cos(theta)) / 12.0))


def c_hat(theta):
    return (150.0 * math.cos(0.5 * theta) - 25.0 * math.cos(1.5 * theta) + 3.0 * math.cos(2.5 * theta)) / 128.0


def y_ops(Ny):
    h = 1.0 / Ny
    I = np.eye(Ny)
    sh = lambda k: np.roll(I, k, axis=1)                                # noqa: E731  (sh(k) x)_j = x_{j+k}
    A = (5178.0 * I + 308.0 * (sh(1) + sh(-1)) - 17.0 * (sh(2) + sh(-2))) / 5760.0
    Dvc = (sh(1) - I) @ np.linalg.inv(A) / h                             # 頂点 j・j + 1 → 中心 j + ½
    Dcv = -Dvc.T
    Ic = (150.0 * (I + sh(1)) - 25.0 * (sh(-1) + sh(2)) + 3.0 * (sh(-2) + sh(3))) / 256.0   # 頂点 → 中心 j + ½
    Iv = Ic.T
    return h, Dvc, Dcv, Ic, Iv


def operators(Ny, theta, matched=False, control=False):
    """歪対称の分けた形の線形化の、移流の項 N と発散 D。matched：ĉ = 1。control：運ぶ項の x の微分だけ、同じ点の上の 4 次の中心差分に替える（対照）。"""
    h, Dvc, Dcv, Ic, Iv = y_ops(Ny)
    yc = (np.arange(Ny) + 0.5) * h
    Uc = np.sin(BETA * yc)
    Uv, dUv = Iv @ Uc, Dcv @ Uc
    s = s_hat(theta, h)
    c = 1.0 if matched else c_hat(theta)
    a = s * c
    if control:
        a = 1j * math.sin(theta) * (4.0 - math.cos(theta)) / (3.0 * h)   # 発散の差分 × 補間、ではない差分
    Nuu = np.diag(Uc * (a + 0.5 * s * c))
    Nuv = 0.5 * c * (Dvc @ np.diag(Uv) + Ic @ np.diag(dUv))
    Nvv = np.diag(Uv * a)
    Z = np.zeros((Ny, Ny))
    N = np.block([[Nuu, Nuv], [Z, Nvv]])
    D = np.hstack([s * np.eye(Ny), Dvc])
    return N, D


def reduced(Ny, theta, **kw):
    N, D = operators(Ny, theta, **kw)
    Q = null_space(D)
    return -(Q.conj().T @ N @ Q), Q, D, N


def growth(Ny, theta, Ts=(20.0, 40.0), **kw):
    L = reduced(Ny, theta, **kw)[0]
    ev = np.linalg.eigvals(L)
    rates = [math.log(np.linalg.norm(expm(T * L), 2)) / T for T in Ts]
    return float(ev.real.max()), rates


def thetas(Ny, Lx):
    Nx = int(round(Lx * Ny))
    return [2.0 * math.pi * m / Nx for m in range(1, Nx // 2 + 1)]


def tools():
    ok = {}
    au = 0.5 * BETA
    r40, r80 = rayleigh_reference(au, 40), rayleigh_reference(au, 80)
    ok["T1"] = abs(r40 - r80) <= 1e-8
    print("(T1) 参照の成長率（α = β/2）%.8f（K = 40 と 80 の差 %.1e）  %s" % (r80, abs(r40 - r80), "当たり" if ok["T1"] else "外れ"))
    e = [abs(growth(Ny, au / Ny, Ts=())[0] / r80 - 1.0) for Ny in (16, 32, 64)]
    sl = [math.log2(e[i] / e[i + 1]) for i in range(2)]
    ok["T2"] = all(x >= 3.5 for x in sl) and e[2] <= 1e-4
    print("(T2) 不安定な箱：成長率の相対の誤差 %s（傾き %s）  %s" % ("・".join("%.2e" % x for x in e), "・".join("%.2f" % x for x in sl), "当たり" if ok["T2"] else "外れ"))
    th = np.linspace(1e-3, math.pi, 400)
    al = np.array([abs(s_hat(t, 1.0)) for t in th])
    ch = np.array([c_hat(t) for t in th])
    w3 = 0.0
    for t in (0.3, 1.7, 3.0):
        L, Q, D, N = reduced(32, t)
        Nm, _ = operators(32, t, matched=True)
        w3 = max(w3, float(np.abs(N - c_hat(t) * Nm).max() / np.abs(N).max()), float(np.abs(D @ Q).max()) * 1e-2)
    od = {}
    for name in ("D", "I"):
        er = []
        for Ny in (16, 32):
            h, Dvc, Dcv, Ic, Iv = y_ops(Ny)
            yv, yc = np.arange(Ny) * h, (np.arange(Ny) + 0.5) * h
            f = np.sin(BETA * yv)
            er.append(float(np.abs(Dvc @ f - BETA * np.cos(BETA * yc)).max()) if name == "D" else float(np.abs(Ic @ f - np.sin(BETA * yc)).max()))
        od[name] = math.log2(er[0] / er[1])
    ok["T3"] = bool((np.diff(al) > 0).all() and (ch >= -1e-15).all()) and w3 <= 1e-12 and od["D"] >= 5.5 and od["I"] >= 5.5
    print("(T3) α̂ の単調 %s、ĉ ≥ 0 %s、(R′) と基底の食い違い %.1e、次数 D_vc %.2f・I_c %.2f  %s" % (bool((np.diff(al) > 0).all()), bool((ch >= -1e-15).all()), w3, od["D"], od["I"], "当たり" if ok["T3"] else "外れ"))
    lam, rates = growth(64, au / 64)
    ok["S1 感度"] = 0.9 <= rates[1] / lam <= 1.3 and rates[1] / rates[0] >= 0.85
    print("(S1 感度) 不安定な箱：固有値の実部の最大 %.5f、時間発展の率（T = 20・40）%.5f・%.5f  %s" % (lam, rates[0], rates[1], "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for t in thetas(16, 0.5):
        for ctl in (False, True):
            lam, rates = growth(16, t, control=ctl)
            fin = fin and math.isfinite(lam) and all(math.isfinite(x) for x in rates)
    ok["T4"] = bool(fin)
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    res = {}
    n1 = True
    for Ny in (32, 64):
        worst, wrate = (-1e9, None), (-1e9, None, None)
        cw = (-1e9, None)
        for t in thetas(Ny, 0.5):
            lam, rates = growth(Ny, t)
            n1 = n1 and (lam <= 1e-6) and (rates[1] <= 0.75 * rates[0] or rates[1] <= 1e-3)
            if lam > worst[0]:
                worst = (lam, t)
            if rates[1] > wrate[0]:
                wrate = (rates[1], rates[0], t)
            lc, _ = growth(Ny, t, Ts=(), control=True)
            if lc > cw[0]:
                cw = (lc, t)
        print("(安定な箱、N_y = %d) 歪対称の分けた形：固有値の実部の最大 %.2e（θ = %.3f）｜ 時間発展の率の最大：T = 40 で %.4e、同じモードの T = 20 で %.4e（θ = %.3f）" % (Ny, worst[0], worst[1], wrate[0], wrate[1], wrate[2]))
        print("    対照（運ぶ項の差分を、発散と別の中心差分に替えた形。記録だけ）：固有値の実部の最大 %.3e（θ = %.3f）" % cw)
    res["N1"] = bool(n1)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in res.items()))


if __name__ == "__main__":
    from _template import entry2
    entry2(tools, main, PRED, __file__)
