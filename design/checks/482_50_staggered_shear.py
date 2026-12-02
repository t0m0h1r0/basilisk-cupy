"""#482 順 50：局所の線形安定のやり直し（順 34 の 6 の続き。**1 回だけ**。外れたら止める）。模型を、骨組みと同じスタガード（MAC）の配置に直した。門つき（`_template.entry`）。
土台：連続の式（非粘性・非圧縮、x に依らないずり流れ U = (sin βy, 0) のまわりの線形化）と、この台本の中の導出。前の台本（`482_34_local_linear_stability.py`）は読み込まない。
G の調査（ノート159 の 6 節、PR #520）は、動機としてだけ使い、値は使わない。**2 次の MAC の移流の形の模型で、骨組みの K-A・G1 の対そのものではない。**

模型
  周期の箱 L_x × 1、格子 h = 1/N_y（x も同じ h）。u は（x の面, y の中心）、v は（x の中心, y の面）、p はセル中心。基の流れ U_c = sin(β y_c)、β = 2π（面の値は両隣の平均）。
  x に依らない基の流れなので、x の格子のモード θ = α h ごとに分かれる。x の記号：スタガードの差分 s = 2i sin(θ/2)/h（発散・勾配）、2 点の平均 c = cos(θ/2)、中心の差分 a = i sin θ/h = s c。
  移流の形（線形化。揺らぎ u・v）
    A（移流の形：Morinishi の Adv.）：u の式 U_c a u + c ½[v_j δU_j + v_{j+1} δU_{j+1}]、v の式 Ū^y a v（δU_j = (U_c[j] − U_c[j−1])/h）
    D（発散の形：Harlow–Welch）：u の式 2 U_c a u + c (v_{j+1} Ū_{j+1} − v_j Ū_j)/h、v の式 Ū^y a v
    S（歪対称の形）：(A + D)/2
  発散 0 の部分空間の上の作用素 L = −Qᴴ N Q（Q：発散 0 の正規直交の基底）。読む量：固有値の実部の最大と、**時間発展の倍率** ‖exp(T L)‖₂ から出す率 ln‖·‖/T（T = 20・40）。

導出（頭の注に固定する式）
  (R) **MAC の移流の形 A は、x のモード θ ごとに、N_A(θ) = c · N_m(α̂)**（N_m：全ての x の微分に同じ波数 α̂ = 2 sin(θ/2)/h を使った、y だけ離散の Rayleigh の問題の移流の項）。
      発散・勾配は同じなので、L_A(θ) = cos(θ/2) · L_m(α̂)。【証：a = s c、v の x の平均が c を掛けるので、どの項にも c が 1 つずつ掛かる】
      ⇒ 格子のモードは、**波数 α̂ = 2 sin(θ/2)/h の物理の問題**（時間の尺度だけ cos(θ/2) 倍）に落ちる。α̂ は θ とともに単調に増え、ナイキストで 2/h：小さい波数（不安定な帯 α < β）へ折り返さない。
      箱の最小の波数が安定（α_min = 2β）なら、どの格子のモードも、連続の問題では安定な波数に落ちる。

2 段の実行
  1 段目 `--tools`
    (T1) 参照：連続の Rayleigh の問題（Fourier–Galerkin、K = 40 と 80 で差 1e-8 以下）。不安定な箱（α = β/2）の成長率。
    (T2) 答えの分かっている行：不安定な箱（L_x = 2、α = β/2）で、形 A・D・S の固有値の実部の最大が、参照の成長率に 2 次で近づく（N_y = 32 → 64 → 128 の相対の誤差の比が 3 以上、N_y = 64 で 5 % 以下）。
    (T3) (R) の恒等式：L_A(θ) − cos(θ/2) L_m(α̂) = 0（相対 1e-12。θ を 3 通り）。発散 0 の基底：‖D Q‖ ≤ 1e-12。
    (S1 感度) 成長が在る時に、時間発展の読みがそれを見る事：不安定な箱で、ln‖exp(T L)‖/T（T = 40）が、固有値の実部の最大の [0.9, 1.3] 倍で、T = 20 の値との比が 0.85 以上（指数の成長）。
    (T4) 通し（値は出さない）：読む行の全ての組を N_y = 16 で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。1 秒未満）
    (T1) 参照の成長率（α = β/2）：1.64147738（K = 40 と 80 の差 3.6e-15）。安定な箱の最小の波数 α = 2β での参照 4.2e-14  当たり
    (T2) 不安定な箱：成長率の相対の誤差（N_y = 32・64・128）：A 1.45e-02・3.65e-03・9.13e-04 ｜ D 1.45e-02・3.65e-03・9.13e-04 ｜ S 1.45e-02・3.65e-03・9.13e-04  当たり
    (T3) (R) の恒等式と、発散 0 の基底の食い違いの最大 1.6e-14  当たり
    (S1 感度) 不安定な箱・形 A：固有値の実部の最大 1.63549、時間発展の率（T = 20・40）1.65501・1.64525  当たり
    (T4) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (S1 感度) 当たり  (T4) 当たり
    （道具の行 T2 で、形 A・D・S の誤差が 3 桁とも同じ値だった。下の (Q3) は、これを見た後に導いた恒等式。）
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


def rayleigh_reference(alpha, K=80):
    """連続の Rayleigh の問題（U = sin βy）の成長率 α·Im c の最大。Fourier–Galerkin（ψ = Σ a_n e^{i n β y}、|n| ≤ K）。"""
    n = np.arange(-K, K + 1)
    k2 = (n * BETA) ** 2 + alpha**2
    m = n.size
    # U (ψ″ − α²ψ + β²ψ) = c (ψ″ − α²ψ)。U = (e^{iβy} − e^{−iβy})/(2i)：成分 n の物が n ± 1 に移る
    M = np.zeros((m, m), complex)
    g = BETA**2 - k2
    for j in range(m):
        if j + 1 < m:
            M[j + 1, j] += g[j] / (2j)
        if j - 1 >= 0:
            M[j - 1, j] -= g[j] / (2j)
    c = np.linalg.eigvals(M / (-k2)[:, None])
    return float(alpha * c.imag.max())


def operators(Ny, theta, form, matched=False):
    """x のモード θ の、移流の項 N（2Ny × 2Ny。u・v の順）、発散 D（Ny × 2Ny）。matched：全ての x の微分に s を使い、平均を 1 にした物（N_m）。"""
    h = 1.0 / Ny
    yc = (np.arange(Ny) + 0.5) * h
    Uc = np.sin(BETA * yc)
    Uf = 0.5 * (np.roll(Uc, 1) + Uc)                                    # 面 j（セル j − 1 と j の間）
    dU = (Uc - np.roll(Uc, 1)) / h                                      # 面 j の δU
    s = 2j * math.sin(0.5 * theta) / h
    c = 1.0 if matched else math.cos(0.5 * theta)
    a = s * c
    I = np.eye(Ny)
    up = np.roll(I, 1, axis=1)                                          # (up x)_j = x_{j+1}
    Nuu_A = np.diag(Uc * a)
    Nuv_A = c * 0.5 * (np.diag(dU) + up @ np.diag(dU))                   # ½[v_j δU_j + v_{j+1} δU_{j+1}]
    Nuu_D = np.diag(2.0 * Uc * a)
    Nuv_D = c * (up @ np.diag(Uf) - np.diag(Uf)) / h                     # (v_{j+1} Ū_{j+1} − v_j Ū_j)/h
    Nvv = np.diag(Uf * a)
    Z = np.zeros((Ny, Ny))
    NA = np.block([[Nuu_A, Nuv_A], [Z, Nvv]])
    ND = np.block([[Nuu_D, Nuv_D], [Z, Nvv]])
    N = {"A": NA, "D": ND, "S": 0.5 * (NA + ND)}[form]
    D = np.hstack([s * I, (up - I) / h])                                # s u_j + (v_{j+1} − v_j)/h
    return N, D


def reduced(Ny, theta, form, matched=False):
    N, D = operators(Ny, theta, form, matched)
    Q = null_space(D)
    return -(Q.conj().T @ N @ Q), Q, D


def growth(Ny, theta, form, Ts=(20.0, 40.0)):
    L, _, _ = reduced(Ny, theta, form)
    ev = np.linalg.eigvals(L)
    rates = [math.log(np.linalg.norm(expm(T * L), 2)) / T for T in Ts]
    return float(ev.real.max()), rates


def thetas(Ny, Lx):
    Nx = int(round(Lx * Ny))
    return [2.0 * math.pi * m / Nx for m in range(1, Nx // 2 + 1)]


def tools():
    ok = {}
    alpha_u = 0.5 * BETA
    r40, r80 = rayleigh_reference(alpha_u, 40), rayleigh_reference(alpha_u, 80)
    ok["T1"] = abs(r40 - r80) <= 1e-8 and r80 > 0.05
    print("(T1) 参照の成長率（α = β/2）：%.8f（K = 40 と 80 の差 %.1e）。安定な箱の最小の波数 α = 2β での参照 %.1e  %s" % (r80, abs(r40 - r80), rayleigh_reference(2 * BETA, 80), "当たり" if ok["T1"] else "外れ"))
    good = True
    row = []
    for form in ("A", "D", "S"):
        e = []
        for Ny in (32, 64, 128):
            th = alpha_u / Ny                                            # θ = α h
            lam, _ = growth(Ny, th, form, Ts=())
            e.append(abs(lam / r80 - 1.0))
        row.append("%s %s" % (form, "・".join("%.2e" % x for x in e)))
        good = good and e[1] <= 0.05 and e[0] / e[1] >= 3.0 and e[1] / e[2] >= 3.0
    ok["T2"] = bool(good)
    print("(T2) 不安定な箱：成長率の相対の誤差（N_y = 32・64・128）：%s  %s" % (" ｜ ".join(row), "当たり" if ok["T2"] else "外れ"))
    w3 = 0.0
    for th in (0.3, 1.7, 3.0):
        LA, Q, D = reduced(32, th, "A")
        Nm, _ = operators(32, th, "A", matched=True)
        Lm = -(Q.conj().T @ Nm @ Q)
        w3 = max(w3, float(np.abs(LA - math.cos(0.5 * th) * Lm).max() / np.abs(LA).max()), float(np.abs(D @ Q).max()))
    ok["T3"] = w3 <= 1e-12
    print("(T3) (R) の恒等式と、発散 0 の基底の食い違いの最大 %.1e  %s" % (w3, "当たり" if ok["T3"] else "外れ"))
    lam, rates = growth(64, alpha_u / 64, "A")
    ok["S1 感度"] = 0.9 <= rates[1] / lam <= 1.3 and rates[1] / rates[0] >= 0.85
    print("(S1 感度) 不安定な箱・形 A：固有値の実部の最大 %.5f、時間発展の率（T = 20・40）%.5f・%.5f  %s" % (lam, rates[0], rates[1], "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for form in ("A", "D", "S"):
        for th in thetas(16, 0.5):
            lam, rates = growth(16, th, form)
            fin = fin and math.isfinite(lam) and all(math.isfinite(x) for x in rates)
    ok["T4"] = bool(fin)
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    raise SystemExit("読む行は、見込みを固定してから足す")


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
