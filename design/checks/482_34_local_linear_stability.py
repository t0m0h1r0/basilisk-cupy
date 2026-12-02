"""#482 順 34 の 6（局所の線形安定：基の流れのまわりで線形化した離散の作用素の固有値）の自己点検。ソルバーは動かさない。
材料は G の調査（ノート159 の版 0.1、PR #520：Gassner らの結果の G の読み。C の確認前）。ここでは、その機構を D の小さい模型で確かめ直す（文献の値は使わない）。

(B) Burgers の式 u_t + α (u²/2)_x + (1 − α) u u_x = 0（周期、x ∈ [−1, 1)）。基の流れ ũ = sin(πx − 0.7) + 2。
    離散の右辺 R(u) = −[α D(u²/2) + (1 − α) u ∘ D u] のヤコビ行列 J = −[α D Ũ + (1 − α)(Ũ D + diag(Dũ))] の、固有値の実部の最大。
    D：周期の差分（記号で作る）：2 次の中心、6 次のコンパクト（CCD の 1 階微分の記号 9 sinθ (4 + cosθ) / (24 + 20 cosθ + cos 2θ)）。
    α = 1（発散の形）と α = 2/3（エネルギーを保存する分けた形）。連続の線形化の問題の成長率は 0。
(K) 非圧縮、x に依らないずり流れ U = (f(y), 0)、f = sin(2πy) + 0.3、y ∈ [0, 1)（周期）、x の周期は 1/2（最小の波数 4π = ずりの波数の 2 倍：連続の問題は安定）。
    x の向きは Fourier のモードに分かれるので、x の格子のモードごとに、y だけの固有値の問題になる：
       λ v1 = −[i a f v1 + S1] − i d p、 λ v2 = −[i a f v2] − D_y p、 i d v1 + D_y v2 = 0。
    a：移流の x の微分の記号、d：発散・勾配の x の微分の記号（格子のモード θ = k h での値）。
    S1（基の流れの勾配の項）：移流の形 f′ v2、発散の形 i (a − d) f v1 + [D_y, f] v2、歪対称の形 = その平均。
    組：(cc2) a = d = 2 次の中心、(cc6) a = d = 6 次のコンパクト、(mac2) a = 2 次の中心・d = スタガードの 2 次 (2/h) sin(θ/2)、(mac6) a = 6 次のコンパクト・d = スタガードの 2 次。
    D_y は 6 次のコンパクト（周期）。読む量：x の格子のモード全ての上での、固有値の実部の最大。N_y = 16・32・64（N_x = N_y / 2、h は同じ）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 記号の次数：2 次の中心 2、6 次のコンパクト 6、スタガードの 2 次 2（小さい θ での誤差の傾き、±0.1）。
    (T2) (B) の α = 1：実部の最大が 1e-8 以下（J = −D Ũ は、歪対称の行列と相似）。
    (T3) (K)：一様な流れ（f = 定数）で、4 つの組・3 つの形の全てが 1e-8 以下。射影が冪等（1e-10）。
    (T4) (K) の物理の不安定：a = d = α（厳密な波数）で α = π（ずりの波数の半分）の時、実部の最大が 0.3 以上（連続の Kolmogorov 流の長波の不安定。格子 32・64 で 5 % 以内に一致）。
    (T5) 通し（値は出さない）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    (T1) 記号の次数：2 次の中心 2.00、6 次のコンパクト 6.02、スタガードの 2 次 2.00  当たり
    (T2) Burgers、α = 1：実部の最大の絶対値 6.4e-14  当たり
    (T3) 一様な流れ：実部の最大の絶対値 6.9e-15（4 つの組 × 3 つの形）。射影の冪等からのずれ 8.0e-16  当たり
    (T4) 物理の不安定（厳密な波数 α = π、ずりの波数 2π）：実部の最大 1.6415（N_y = 32）・1.6415（64）  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (T5) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット 25fddc9 より後、実行より前に固定。線は動かさない）
    (L1) Burgers、α = 2/3、2 次の中心：実部の最大が N = 40 で 0.1 以上、かつ、N = 20〜160 の最大 ÷ 最小が 2 以下（格子を細かくしても下がらない）。
         根拠：J = −DŨ + (1 − α)([D, Ũ] − diag(Dũ))。格子の尺度の揺らぎでは [D, Ũ]v ≈ −ũ_x v（2 次の中心）なので、ũ_x < 0 の所で、成長率 ≈ 2(1 − α)|ũ_x|。
    (L2) 同、6 次のコンパクト：実部の最大が、N = 40・80 で 2 次の中心以上（次数を上げても消えない。ナイキストでの記号の傾きが 5.4 倍なので、むしろ大きい、と見込む）。最大 ÷ 最小が 2 以下。確からしさは中。
    (L3) 非圧縮のずり流れ、移流の形、同じ記号（cc2・cc6）：実部の最大は、N_y = 64 で 32 の 0.8 倍以下（か、1e-6 以下）。
         根拠：x に依らない基の流れでは、x のモードごとに、波数 α̃ = 記号の値 の Rayleigh の問題に厳密に帰着する。この箱では全ての α̃ がずりの波数より大きく、連続の問題は安定。
         残る実部は、連続スペクトルの近似から来る物で、格子とともに減る、と見込む。確からしさは中。
    (L5) 同、発散の形・歪対称の形（cc6）：実部の最大が N_y = 64 で 0.05 以上、かつ、32 の 0.8 倍以上（格子で消えない偽の成長が在る：Burgers と同じ型。基の流れの勾配の項の、積の微分の食い違い [D_y, f] − f′ から）。確からしさは中の下。
         外れた時の読み：非圧縮のずり流れでは、発散・歪対称の形にも、格子で消えない偽の成長は出ない（この模型の範囲で）。
    スタガードの記号を混ぜた組（mac2・mac6）は記録（線なし）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402


def sym(kind, th):
    """1 階微分の記号 × h（実数。微分の固有値は i × これ ÷ h）。"""
    if kind == "c2":
        return np.sin(th)
    if kind == "c6":
        return 9.0 * np.sin(th) * (4.0 + np.cos(th)) / (24.0 + 20.0 * np.cos(th) + np.cos(2.0 * th))
    if kind == "s2":
        return 2.0 * np.sin(0.5 * th)
    if kind == "exact":
        return th
    raise ValueError(kind)


def circulant(kind, n, length):
    """周期の n 点（長さ length）の、1 階微分の行列（実）。"""
    h = length / n
    k = np.fft.fftfreq(n, d=1.0 / n)
    th = 2.0 * np.pi * k / n
    lam = 1j * sym(kind, th) / h
    if n % 2 == 0:
        lam[n // 2] = 0.0
    F = np.fft.fft(np.eye(n), axis=0)
    return np.real(np.fft.ifft(lam[:, None] * F, axis=0))


# ----------------------------------------------------------- (B) -----------------------------------------------------------
def burgers_maxre(kind, n, alpha):
    x = -1.0 + 2.0 * np.arange(n) / n
    ub = np.sin(np.pi * x - 0.7) + 2.0
    D = circulant(kind, n, 2.0)
    U = np.diag(ub)
    J = -(alpha * D @ U + (1.0 - alpha) * (U @ D + np.diag(D @ ub)))
    ev = np.linalg.eigvals(J)
    return float(ev.real.max())


# ----------------------------------------------------------- (K) -----------------------------------------------------------
PAIRS = {"cc2": ("c2", "c2"), "cc6": ("c6", "c6"), "mac2": ("c2", "s2"), "mac6": ("c6", "s2")}


def shear_problem(ny, a, d, form, f, fp, Dy):
    """x の記号 a（移流）・d（発散と勾配）〔どちらも 1/長さ の単位の実数〕での、y だけの問題の行列 J（2 ny 次）。"""
    eye = np.eye(ny)
    Fm, Fp = np.diag(f), np.diag(fp)
    comm = Dy @ Fm - Fm @ Dy                                      # [D_y, f]
    T = 1j * a * Fm
    if form == "adv":
        S11, S12 = np.zeros((ny, ny)), Fp
    elif form == "div":
        S11, S12 = 1j * (a - d) * Fm, comm
    else:
        S11, S12 = 0.5j * (a - d) * Fm, 0.5 * (comm + Fp)
    A = np.block([[T + S11, S12], [np.zeros((ny, ny)), T]])
    c = np.hstack([1j * d * eye, Dy])                            # 発散
    g = np.vstack([1j * d * eye, Dy])                            # 勾配
    P = np.eye(2 * ny) - g @ np.linalg.pinv(c @ g) @ c
    return -P @ A @ P, P


def shear_maxre(ny, pair, form, drift=0.3, exact_alpha=None, uniform=False):
    h = 1.0 / ny
    y = (np.arange(ny) + 0.5) * h
    f = (np.zeros(ny) if uniform else np.sin(2.0 * np.pi * y)) + drift
    fp = np.zeros(ny) if uniform else 2.0 * np.pi * np.cos(2.0 * np.pi * y)
    Dy = circulant("c6", ny, 1.0)
    best = (-1e300, 0.0)
    if exact_alpha is not None:
        modes = [(exact_alpha, exact_alpha, 0.0)]
    else:
        nx = ny // 2                                             # x の長さ 1/2、同じ h
        modes = []
        for k in range(1, nx // 2 + 1):
            th = 2.0 * np.pi * k / nx
            modes.append((sym(PAIRS[pair][0], th) / h, sym(PAIRS[pair][1], th) / h, th))
    for a, d, th in modes:
        J, _ = shear_problem(ny, a, d, form, f, fp, Dy)
        m = float(np.linalg.eigvals(J).real.max())
        if m > best[0]:
            best = (m, th)
    return best


def tools():
    ok = {}
    ords = {}
    for kind in ("c2", "c6", "s2"):
        e = [abs(sym(kind, t) - t) for t in (0.2, 0.1)]
        ords[kind] = math.log2(e[0] / e[1]) - 1.0
    ok["T1"] = abs(ords["c2"] - 2.0) <= 0.1 and abs(ords["c6"] - 6.0) <= 0.1 and abs(ords["s2"] - 2.0) <= 0.1
    print("(T1) 記号の次数：2 次の中心 %.2f、6 次のコンパクト %.2f、スタガードの 2 次 %.2f  %s" % (ords["c2"], ords["c6"], ords["s2"], "当たり" if ok["T1"] else "外れ"))
    b1 = max(abs(burgers_maxre(k_, n_, 1.0)) for k_ in ("c2", "c6") for n_ in (20, 40, 80))
    ok["T2"] = b1 <= 1e-8
    print("(T2) Burgers、α = 1：実部の最大の絶対値 %.1e  %s" % (b1, "当たり" if ok["T2"] else "外れ"))
    u1 = max(abs(shear_maxre(16, p_, f_, uniform=True)[0]) for p_ in PAIRS for f_ in ("adv", "div", "skew"))
    y = (np.arange(16) + 0.5) / 16
    _, P = shear_problem(16, 7.0, 6.0, "adv", np.sin(2 * np.pi * y), 2 * np.pi * np.cos(2 * np.pi * y), circulant("c6", 16, 1.0))
    idem = float(np.abs(P @ P - P).max())
    ok["T3"] = u1 <= 1e-8 and idem <= 1e-10
    print("(T3) 一様な流れ：実部の最大の絶対値 %.1e（4 つの組 × 3 つの形）。射影の冪等からのずれ %.1e  %s" % (u1, idem, "当たり" if ok["T3"] else "外れ"))
    g = [shear_maxre(n_, None, "adv", exact_alpha=math.pi)[0] for n_ in (32, 64)]
    ok["T4"] = min(g) >= 0.3 and abs(g[0] / g[1] - 1.0) <= 0.05
    print("(T4) 物理の不安定（厳密な波数 α = π、ずりの波数 2π）：実部の最大 %.4f（N_y = 32）・%.4f（64）  %s" % (g[0], g[1], "当たり" if ok["T4"] else "外れ"))
    fin = all(np.isfinite(shear_maxre(16, p_, f_)[0]) for p_ in PAIRS for f_ in ("adv", "div", "skew")) and np.isfinite(burgers_maxre("c6", 20, 2.0 / 3.0))
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    hit = {}
    bv = {}
    for kind in ("c2", "c6"):
        bv[kind] = [burgers_maxre(kind, n, 2.0 / 3.0) for n in (20, 40, 80, 160)]
        print("(B) Burgers、α = 2/3、%s：実部の最大 %s（N = 20・40・80・160）" % ({"c2": "2 次の中心", "c6": "6 次のコンパクト"}[kind], "・".join("%.4f" % v for v in bv[kind])))
    hit["L1"] = bv["c2"][1] >= 0.1 and max(bv["c2"]) / min(bv["c2"]) <= 2.0
    hit["L2"] = bv["c6"][1] >= bv["c2"][1] and bv["c6"][2] >= bv["c2"][2] and max(bv["c6"]) / min(bv["c6"]) <= 2.0
    kv = {}
    for pair in PAIRS:
        for form in ("adv", "div", "skew"):
            vals = [shear_maxre(ny, pair, form) for ny in (16, 32, 64)]
            kv[(pair, form)] = vals
            print("(K) %s、%s：実部の最大 %s（N_y = 16・32・64）。最大になる x のモード θ/π = %s" % (
                pair, {"adv": "移流の形", "div": "発散の形", "skew": "歪対称の形"}[form], "・".join("%.4e" % v[0] for v in vals), "・".join("%.2f" % (v[1] / math.pi) for v in vals)), flush=True)
    hit["L3"] = all(kv[(p_, "adv")][2][0] <= max(0.8 * kv[(p_, "adv")][1][0], 1e-6) for p_ in ("cc2", "cc6"))
    hit["L5"] = all(kv[("cc6", f_)][2][0] >= 0.05 and kv[("cc6", f_)][2][0] >= 0.8 * kv[("cc6", f_)][1][0] for f_ in ("div", "skew"))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    else:
        main()
