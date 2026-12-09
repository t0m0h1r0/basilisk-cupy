"""#482 順 9（純相の中の高次の保存型の輸送と、帯への切り替え）の自己点検：内部が多段（RK4）、帯が 1 ステップの時の、境の流束の受け渡し。
1 次元・周期・単相（運ぶ速さ a = 1 は凍結）、帯は格子に固定（切り替えは見ない：順 14）。ソルバーは動かさない。

形（設計の文の 2 節）
    面 i = セル i と i+1 の間。帯のセルは x ∈ [0.4, 0.6)。面の流束は、提供側（上流の側）のセルの属する側が決める。
    帯：1 ステップの提供側の値（Φ_i = C u_i。u′_i = u_i − Φ_i + Φ_{i−1}）。
    内部：線の方法、RK4。面の値は 4 点の中心（内部のセルだけを使う。帯に届く所は片側の 2〜3 点）。
    出る境（内部 → 帯）：内部の段の流束の和 Φ_出 = Δt Σ_s b_s F^{(s)} を、帯の最初のセルが受け取る（流束の帳簿）。
    入る境（帯 → 内部）：帯の 1 ステップの流束 Φ_入 を、内部の段に配る：
        (R0) 全ての段で同じ率 Φ_入/Δt。  (R1) 時刻の 1 次式：Φ_入/Δt + F′(t − t_中)、F′ = a (u_帯の端(t+Δt) − u_帯の端(t))/Δt。
        どちらも Σ_s b_s F^{(s)} Δt = Φ_入（RK4 は Σ b_s (c_s − ½) = 0）なので、保存は厳密。
    導出の見込み：(R0) と (R1) の解の差 d_R は、1 ステップあたり C Δt² F′ の程度、合計で a Δt² F′ T/h の程度（同じ格子では Δt²、同じ C では h の 1 次）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 帯なし（全て内部）：sin の並進 0.4、C = 0.1 で、誤差の次数（N = 64 → 128）が 3.5 以上。総量の変化が丸め。
    (T2) 全て帯（提供側）：誤差の次数（N = 128 → 256）が [0.7, 1.3]。総量の変化が丸め。
    (T3) 帯つき：(R0)・(R1) とも、総量の変化が丸め（1e-12）。終わりの時刻は、全ての本で並進 0.4 に一致（台本が確かめる）。値は有限。
  2 段目（見込みを固定してから。引数なし）
    (R-t) 同じ格子（N = 256）、C = 0.4 → 0.2 → 0.1：d_R の比。
    (R-h) 同じ C（0.2）、N = 128 → 256 → 512：d_R の次数。
    記録：(R0)・(R1) の、厳密な並進との誤差（最大）。

1 段目の記録（`--tools`。最初の実行で全て当たり。作りの誤りの直しは無し）
  (T1) 誤差 1.29e-04・8.12e-06（次数 4.00）、総量の変化 2.2e-14。(T2) 誤差 1.05e-01・5.40e-02（次数 0.96）、総量 2.8e-14。(T3) 総量の変化の最大 6.4e-14、有限。

2 段目の見込み（道具の行のコミット `a741532` の後、実行の前に固定）
  (R-t) 同じ格子（N = 256）で、d_R(C)/d_R(C/2) が 2 つとも [3.2, 4.8]（中：配り方の差は、同じ格子では Δt² の型）。
  (R-h) 同じ C（0.2）で、d_R の次数（128 → 256 → 512）が 2 つとも [0.6, 1.4]（中：同じ C では h の 1 次）。
  外れが教えること：(R-t) の比が 2 に近い → 段に一定の率で配る (R0) は、同じ格子で Δt の 1 次の差を作る：(R0) は使えない。8 に近い → 導出より良い。
  (R-h) が 2 に近い → 配り方の差は、帯の誤差より 1 次高く、(R0) で足りる。0 に近い → 格子に依らない差：導出の誤り。

2 段目の結果（固定 `c67b0bb`）：(R-t)・(R-h) 当たり。d_R = 1.377e-04・3.450e-05・8.624e-06（比 3.99・4.00）、7.565e-05・3.450e-05・1.542e-05（次数 1.13・1.16）。
  厳密な並進との誤差は (R0)・(R1) とも 1.0e-02〜3.6e-02（提供側の帯の誤差）。
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

B_RK = np.array([1.0, 2.0, 2.0, 1.0]) / 6.0
C_RK = np.array([0.0, 0.5, 0.5, 1.0])
TRAVEL = 0.4


def layout(n, mode):
    x = (np.arange(n) + 0.5) / n
    if mode == "none":
        band = np.zeros(n, bool)
    elif mode == "all":
        band = np.ones(n, bool)
    else:
        band = (x >= 0.4) & (x < 0.6)
    return x, band


def face_values(u, band):
    """内部の面（提供側のセル i が内部）の値。内部のセルだけを使う。帯の面・入る境の面は NaN（別に与える）。"""
    n = u.size
    f = np.full(n, np.nan)
    inner = ~band
    for i in range(n):
        if not inner[i]:
            continue
        im2, im1, ip1, ip2 = (i - 2) % n, (i - 1) % n, (i + 1) % n, (i + 2) % n
        if not inner[ip1]:                                     # 出る境の面：片側（3 点、内部が足りなければ 2 点）
            if inner[im1] and inner[im2]:
                f[i] = (11.0 * u[i] - 7.0 * u[im1] + 2.0 * u[im2]) / 6.0
            else:
                f[i] = 1.5 * u[i] - 0.5 * u[im1]
        elif inner[im1] and inner[ip2]:
            f[i] = (-u[im1] + 7.0 * u[i] + 7.0 * u[ip1] - u[ip2]) / 12.0
        elif inner[im1]:                                       # i+2 が帯：上流寄りの 3 点
            f[i] = (-u[im1] + 5.0 * u[i] + 2.0 * u[ip1]) / 6.0
        else:                                                  # i−1 が帯（内部の最初のセル）：2 点の中心
            f[i] = 0.5 * (u[i] + u[ip1])
    return f


def run(n, C, mode, reg="R0"):
    """u の並びと、総量の変化の最大。流束は「1 ステップに通る量 ÷ h」の単位（a = 1、率は C × 面の値）。"""
    x, band = layout(n, mode)
    steps = int(round(TRAVEL * n / C))
    assert abs(steps * C / n - TRAVEL) < 1e-12, "終わりの時刻が一致しない"
    u = np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    tot0, dtot = float(u.sum()), 0.0
    inner = ~band
    idx = np.arange(n)
    bfaces = band                                              # 面 i の提供側 = セル i
    j_in = [i for i in idx if band[i] and inner[(i + 1) % n]]  # 入る境の面（帯の最後のセルの上の面）
    j_out = [i for i in idx if inner[i] and band[(i + 1) % n]]  # 出る境の面
    for _ in range(steps):
        phi_band = C * u                                       # 帯の面の 1 ステップの流束（提供側）
        slope = {}
        for i in j_in:                                         # 帯の端のセルの、終わりの値（帯が 2 セル以上なら、内部に依らない）
            im1 = (i - 1) % n
            if band[im1]:
                u_end = u[i] - phi_band[i] + phi_band[im1]
                slope[i] = C * (u_end - u[i])                  # 率の変化（1 ステップあたり）
            else:
                slope[i] = 0.0
        acc = np.zeros(n)                                      # 内部の面の、段の流束の和
        k_sum = np.zeros(n)
        v = u.copy()
        ks = []
        for s in range(4):
            if s == 0:
                v = u.copy()
            elif s in (1, 2):
                v = u + 0.5 * ks[-1]
            else:
                v = u + ks[-1]
            F = C * face_values(v, band)                       # 内部の面
            for i in j_in:
                F[i] = phi_band[i] + (slope[i] * (C_RK[s] - 0.5) if reg == "R1" else 0.0)
            F[np.isnan(F)] = 0.0                               # 帯の中の面（内部の式には入らない）
            k = np.zeros(n)
            k[inner] = (-(F - np.roll(F, 1)))[inner]
            ks.append(k)
            acc += B_RK[s] * F
            k_sum += B_RK[s] * k
        new = u.copy()
        new[inner] = (u + k_sum)[inner]
        phi = phi_band.copy()                                  # 帯の更新：帯の面は提供側、出る境の面は帳簿の値
        for i in j_out:
            phi[i] = acc[i]
        upd = u - phi + np.roll(phi, 1)
        new[band] = upd[band]
        u = new
        dtot = max(dtot, abs(float(u.sum()) - tot0))
    xe = x - TRAVEL
    exact = np.sin(2 * np.pi * xe) + 0.5 * np.cos(4 * np.pi * xe)
    return u, dtot, float(np.abs(u - exact).max())


def tools():
    ok = {}
    e = [run(n, 0.1, "none")[2] for n in (64, 128)]
    c1 = max(run(n, 0.1, "none")[1] for n in (64, 128))
    o1 = float(np.log2(e[0] / e[1]))
    ok["T1"] = o1 >= 3.5 and c1 <= 1e-11
    print("(T1) 帯なし：誤差 %.2e・%.2e（次数 %.2f）、総量の変化 %.1e  %s" % (e[0], e[1], o1, c1, "当たり" if ok["T1"] else "外れ"))
    e = [run(n, 0.4, "all")[2] for n in (128, 256)]
    c2 = max(run(n, 0.4, "all")[1] for n in (128, 256))
    o2 = float(np.log2(e[0] / e[1]))
    ok["T2"] = 0.7 <= o2 <= 1.3 and c2 <= 1e-11
    print("(T2) 全て帯：誤差 %.2e・%.2e（次数 %.2f）、総量の変化 %.1e  %s" % (e[0], e[1], o2, c2, "当たり" if ok["T2"] else "外れ"))
    cons, fin = 0.0, True
    for reg in ("R0", "R1"):
        for n, C in ((128, 0.2), (256, 0.4)):
            u, d, _ = run(n, C, "band", reg)
            cons, fin = max(cons, d), fin and bool(np.isfinite(u).all())
    ok["T3"] = cons <= 1e-12 and fin
    print("(T3) 帯つき：(R0)・(R1) の総量の変化の最大 %.1e、有限 %s  %s" % (cons, fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))


def main():
    hit = {}
    d, err = {}, {}
    for n, C in ((256, 0.4), (256, 0.2), (256, 0.1), (128, 0.2), (512, 0.2)):
        u0, _, e0 = run(n, C, "band", "R0")
        u1, _, e1 = run(n, C, "band", "R1")
        d[(n, C)], err[(n, C)] = float(np.abs(u0 - u1).max()), (e0, e1)
    rt = (d[(256, 0.4)] / d[(256, 0.2)], d[(256, 0.2)] / d[(256, 0.1)])
    rh = (float(np.log2(d[(128, 0.2)] / d[(256, 0.2)])), float(np.log2(d[(256, 0.2)] / d[(512, 0.2)])))
    hit["R-t"] = all(3.2 <= r <= 4.8 for r in rt)
    hit["R-h"] = all(0.6 <= r <= 1.4 for r in rh)
    print("(R-t) N = 256、C = 0.4・0.2・0.1：d_R = %.3e・%.3e・%.3e、比 %.2f・%.2f  %s" % (d[(256, 0.4)], d[(256, 0.2)], d[(256, 0.1)], rt[0], rt[1], "当たり" if hit["R-t"] else "外れ"))
    print("(R-h) C = 0.2、N = 128・256・512：d_R = %.3e・%.3e・%.3e、次数 %.2f・%.2f  %s" % (d[(128, 0.2)], d[(256, 0.2)], d[(512, 0.2)], rh[0], rh[1], "当たり" if hit["R-h"] else "外れ"))
    print("記録：厳密な並進との誤差（最大）(R0)／(R1)：" + "  ".join("N = %d・C = %g：%.3e／%.3e" % (n, C, *err[(n, C)]) for (n, C) in err))
    print("まとめ：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))


if __name__ == "__main__":
    tools() if "--tools" in sys.argv else main()
