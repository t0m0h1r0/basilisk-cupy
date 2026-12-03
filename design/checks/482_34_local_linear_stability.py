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

  2 段目の実行の記録（10527b5 の後。約 1 秒）
    (B) Burgers、α = 2/3、2 次の中心：実部の最大 0.0000・0.0000・0.0000・0.0000（N = 20・40・80・160）
    (B) Burgers、α = 2/3、6 次のコンパクト：実部の最大 0.0000・0.0000・0.0000・0.0000（N = 20・40・80・160）
    (K) cc2、移流の形：実部の最大 7.1054e-15・4.2867e-14・1.4064e-13（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.38・0.31
    (K) cc2、発散の形：実部の最大 5.7378e+00・7.0846e+00・7.8641e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.50・0.25・0.12
    (K) cc2、歪対称の形：実部の最大 1.9388e+00・2.4659e+00・2.7314e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.75・0.88・0.06
    (K) cc6、移流の形：実部の最大 1.6962e-14・8.5192e-14・2.1664e-13（N_y = 16・32・64）。最大になる x のモード θ/π = 0.50・0.88・0.81
    (K) cc6、発散の形：実部の最大 5.5276e+00・6.7364e+00・7.6213e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.12・0.12
    (K) cc6、歪対称の形：実部の最大 1.8428e+00・2.4555e+00・2.7309e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.12・0.06
    (K) mac2、移流の形：実部の最大 2.7217e+00・2.9848e+00・3.0821e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 1.00・1.00・1.00
    (K) mac2、発散の形：実部の最大 6.5199e+00・7.1320e+00・7.8940e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.75・0.25・0.12
    (K) mac2、歪対称の形：実部の最大 1.9462e+00・2.4912e+00・2.7400e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.12・0.06
    (K) mac6、移流の形：実部の最大 2.7217e+00・2.9848e+00・3.0821e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 1.00・1.00・1.00
    (K) mac6、発散の形：実部の最大 5.4353e+00・6.6999e+00・7.6156e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.12・0.12
    (K) mac6、歪対称の形：実部の最大 1.8523e+00・2.4478e+00・2.7281e+00（N_y = 16・32・64）。最大になる x のモード θ/π = 0.25・0.12・0.06
    まとめ：(L1) 外れ  (L2) 外れ  (L3) 当たり  (L5) 当たり
    外れの中身（L1・L2）：Burgers の分けた形は、この模型（周期・一様の格子の差分）では、α = 2/3 でも固有値の実部が丸め（桁を増やして見た値：最大 4e-11 以下。α = 1/2・0 でも同じ）。
      D の見込みの根拠（格子の尺度の揺らぎに、係数を凍結した局所の成長率を当てる）は、固有値の読みとしては誤り。数値域の上端（(J + Jᵀ)/2 の最大の固有値）は正で、
      α = 2/3 で 1.42〜1.57、α = 0 で 4.3〜10.5（6 次のコンパクトでは格子とともに増える）：過渡の増幅の余地は在るが、固有値は中立。
      G の調査が伝える Gassner らの値（DG-SBP で実部 約 1.03）は、要素に分けた作用素での結果で、この周期の差分には出ない。

  3 段目（`--follow`。(K) の結果の突き合わせと、原因の切り分け。見込みは、この記録より後・実行より前に固定）
    (X1) 突き合わせ：x の向きを Fourier に分けない、2 次元の全体の作用素（N_y = 16、N_x = 8、cc6、歪対称の形と移流の形）の固有値の実部の最大が、分けた形の値（1.8428e+00、中立）と相対 1e-6 で一致（移流の形は 1e-8 以下）。
    (X2) 原因：y の微分を厳密な記号（スペクトル）に替えると、[D_y, f] − f′ は、積の折り返しの分だけになる。見込み：歪対称の形・発散の形の実部の最大（N_y = 64、cc6 の x の記号）が、6 次のコンパクトの時の 0.5 倍以下。
         外れた時の読み：原因は、y の微分の記号の形（ナイキストで 0 に戻る）ではない。
    (X3) 記録（線なし）：歪対称の形で最大になる固有ベクトルの、y の波数の重心（ナイキストに対する割合）。

  3 段目の実行の記録（76b479c の後。約 1 秒）
    (X1) 2 次元の全体の作用素（N_y = 16、N_x = 8、cc6）：歪対称の形 1.842323e+00（分けた形 1.842779e+00）、移流の形 1.08e-03（分けた形 1.70e-14）
    (X2) y の微分を厳密な記号に（N_y = 64、cc6）：移流 2.52e-13、発散 3.9874e+01、歪対称 1.7429e+01 ｜ 6 次のコンパクトの時：2.17e-13、7.6213e+00、2.7309e+00
    (X3) 歪対称の形（N_y = 64、cc6）で最大の固有値 2.7309 + 0.00 i のモード：x のモード θ/π = 0.062、v2 の y の波数の重心 ÷ ナイキスト = 1.00
    まとめ：(X1) 外れ  (X2) 外れ
    外れの中身
      (X1) 歪対称の形：全体 1.842323、分けた形 1.842779（相対の差 2.5e-4。線 1e-6 の外）。移流の形：全体 1.08e-03（線 1e-8 の外）。
           成長するモードが 2 次元の全体の作用素にも在ることは合う（4 桁）が、固有値は丸めの水準では一致しない。非正規な行列の固有値の敏感さと、全体の作用素の 0 の固有値の縮退の疑い（確かめていない）。
           **固有値の値そのものを、6 桁以上で読む使い方はできない。**
      (X2) y の微分を厳密な記号に替えると、実部は小さくならず、大きくなった（発散 39.9、歪対称 17.4）。原因は「記号がナイキストで 0 に戻る形」ではない。
      (X3) 成長するモードの v2 は、y の波数の重心がナイキストそのもの（1.00）。
    読み：成長するのは、y の向きの「のこぎり波」の成分。同じ点に置いた配置では、D_y がこの成分を 0 にするので、発散が見えず、圧力で抑えられない（奇偶の分離）。
      発散の形・歪対称の形では、D_y(f v2) を通じて、この成分が基の流れと結び付く。**同じ点に置いた配置に固有の現象で、スタガードの配置（発散の記号がナイキストで 0 にならない）には、そのままは当てはまらない。**
    この順の見込みは 6 行のうち 4 行が外れ（L1・L2・X1・X2）。模型が骨組みの配置を表していないと分かったので、ここで止める。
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


def full2d_maxre(ny, form, kind="c6", drift=0.3):
    """x を Fourier に分けない、2 次元（N_x = N_y / 2、x の長さ 1/2）の全体の作用素。配置は同じ点（コロケート）。"""
    nx = ny // 2
    h = 1.0 / ny
    Dx1, Dy1 = circulant(kind, nx, 0.5), circulant("c6", ny, 1.0)
    Ix, Iy = np.eye(nx), np.eye(ny)
    Dx, Dy = np.kron(Dx1, Iy), np.kron(Ix, Dy1)                  # 添字 = i * ny + j
    y = (np.arange(ny) + 0.5) * h
    f = np.tile(np.sin(2.0 * np.pi * y) + drift, nx)
    fp = np.tile(2.0 * np.pi * np.cos(2.0 * np.pi * y), nx)
    Fm, Fp = np.diag(f), np.diag(fp)
    Z = np.zeros_like(Dx)
    adv = np.block([[Fm @ Dx, Fp], [Z, Fm @ Dx]])
    div = np.block([[2.0 * Dx @ Fm, Dy @ Fm], [Z, Dx @ Fm]])
    A = adv if form == "adv" else (div if form == "div" else 0.5 * (adv + div))
    c = np.hstack([Dx, Dy])
    g = np.vstack([Dx, Dy])
    P = np.eye(2 * nx * ny) - g @ np.linalg.pinv(c @ g) @ c
    return float(np.linalg.eigvals(-P @ A @ P).real.max())


def shear_spectral_y(ny, pair, form, drift=0.3):
    h = 1.0 / ny
    y = (np.arange(ny) + 0.5) * h
    f = np.sin(2.0 * np.pi * y) + drift
    fp = 2.0 * np.pi * np.cos(2.0 * np.pi * y)
    Dy = circulant("exact", ny, 1.0)
    nx = ny // 2
    best, vec = -1e300, None
    for k in range(1, nx // 2 + 1):
        th = 2.0 * np.pi * k / nx
        a, d = sym(PAIRS[pair][0], th) / h, sym(PAIRS[pair][1], th) / h
        J, _ = shear_problem(ny, a, d, form, f, fp, Dy)
        best = max(best, float(np.linalg.eigvals(J).real.max()))
    return best


def follow():
    hit = {}
    red = {f_: shear_maxre(16, "cc6", f_)[0] for f_ in ("skew", "adv")}
    ful = {f_: full2d_maxre(16, f_) for f_ in ("skew", "adv")}
    print("(X1) 2 次元の全体の作用素（N_y = 16、N_x = 8、cc6）：歪対称の形 %.6e（分けた形 %.6e）、移流の形 %.2e（分けた形 %.2e）" % (ful["skew"], red["skew"], ful["adv"], red["adv"]))
    hit["X1"] = abs(ful["skew"] / red["skew"] - 1.0) <= 1e-6 and abs(ful["adv"]) <= 1e-8
    sp = {f_: shear_spectral_y(64, "cc6", f_) for f_ in ("adv", "div", "skew")}
    c6 = {f_: shear_maxre(64, "cc6", f_)[0] for f_ in ("adv", "div", "skew")}
    print("(X2) y の微分を厳密な記号に（N_y = 64、cc6）：移流 %.2e、発散 %.4e、歪対称 %.4e ｜ 6 次のコンパクトの時：%.2e、%.4e、%.4e" % (sp["adv"], sp["div"], sp["skew"], c6["adv"], c6["div"], c6["skew"]))
    hit["X2"] = sp["div"] <= 0.5 * c6["div"] and sp["skew"] <= 0.5 * c6["skew"]
    ny = 64
    h = 1.0 / ny
    y = (np.arange(ny) + 0.5) * h
    f, fp = np.sin(2.0 * np.pi * y) + 0.3, 2.0 * np.pi * np.cos(2.0 * np.pi * y)
    Dy = circulant("c6", ny, 1.0)
    best = (-1e300, None, 0.0)
    nx = ny // 2
    for k in range(1, nx // 2 + 1):
        th = 2.0 * np.pi * k / nx
        a = sym("c6", th) / h
        J, _ = shear_problem(ny, a, a, "skew", f, fp, Dy)
        w, V = np.linalg.eig(J)
        i = int(np.argmax(w.real))
        if w[i].real > best[0]:
            best = (float(w[i].real), V[:, i], th)
    v2 = best[1][ny:]
    spec = np.abs(np.fft.fft(v2)) ** 2
    kk = np.abs(np.fft.fftfreq(ny, d=1.0 / ny))
    cen = float((spec * kk).sum() / spec.sum() / (ny / 2))
    print("(X3) 歪対称の形（N_y = 64、cc6）で最大の固有値 %.4f + %.2f i のモード：x のモード θ/π = %.3f、v2 の y の波数の重心 ÷ ナイキスト = %.2f" % (best[0], 0.0, best[2] / math.pi, cen))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--follow" in sys.argv:
        follow()
    else:
        main()
