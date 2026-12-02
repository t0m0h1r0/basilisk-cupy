"""#482 順 14（動く界面で、セルが内部〔高次〕と帯〔低次〕を行き来する時の扱い）の自己点検。小さい模型（ソルバーは動かさない）。
**形・見込みは、流す前に、このコミットに固定して push する。**

(A) 射影の側：帯の印が 1 セル動いた時の、表現の切り替え（1 次元・周期の 1 本の線。2 次元では T は線ごとに掛かる）
    作用素は、順 13（PR #494、`482_13_junction.py`）の (J1) と同じ作り（その台本は main に無いので、作りをここに写す）：
    区間の行はコンパクトな 6 次（u = A U、A は 5 重対角）、帯の頂点 lo..hi の行は単位行列の行、境から 3 行と面の重み H_v を作り替え
    （T 1 = 1、T x = x、H_v = h Tᵀ 1）。T = A⁻¹。印 − は帯 = [n/2 − 6, n/2 + 6]、印 + は 1 セル右。
    2 つの持ち越し方：**U を持ち越す**（U = T⁻ u⁻ をそのまま、u⁺ = A⁺ U）、u を持ち越す（u⁺ = u⁻、U' = T⁺ u⁻）。
    場：u = sin 2π(y − 0.1) exp(cos 2π(y − 0.3))。密度：帯の中央（頂点 n/2）より左が 1、右が 1/r（r = 1・1e3）。帯の端の頂点は純相。
    運動量 P = Σ ρ_v H_v u_v、エネルギー E = ½ Σ ρ_v H_v u_v²。
(B) 輸送の側：帯の印を、ステップの始めの界面の位置で決める（S）・ステップの中央（M）・終わり（E）の 3 通り
    模型は G6 の結合の模型（`prototypes/h1/g6_coupling.py` の `carried`・`band_mask`、`343_h1_candidate2.py` の `geom2`）をそのまま使い、
    印を作る時の界面の位置だけを a + s、b + s（s = 0・C h/2・C h）にずらす（切れた面 `cut` は実際の配置のまま）。
    一様な並進 0.375、初期値 sin 2πx、密度比 1e3、帯 B1（提供側）・B2（KCp0）、k = 4。
    **比べる本は、全て同じ終わりの時刻**（ステップの数 = 0.375 N / C が整数になる C・N だけを使い、台本が確かめる）。
    d_SM = max|w_S − w_M|、d_EM = max|w_E − w_M|、対称の部分 d_sym = max|(w_S + w_E)/2 − w_M|。

見込み（実行の前に固定）
  (A1) U を持ち越す：P⁻ = h Σ ρ_v U_v = P⁺ が丸め（相対 1e-12）。r = 1・1e3 の両方（強：H_v = h Tᵀ 1 と、境につながる帯の頂点が純相）。
  (A2) u を持ち越す：P の変化は丸めにならない（相対 1e-10 より大きい）（中）。
  (A3) U を持ち越す：max|u⁺ − u⁻| の次数（N = 128 → 256）が [1.7, 2.3]。変わる頂点は 20 個以下（局所）（中）。
  (A4) U を持ち越す：|E⁺ − E⁻| の次数（128 → 256）が 2.7 以上（中）。
  (A5) u を持ち越す：発散の変化 max|Δ(T⁺u⁻ − T⁻u⁻)|/h の次数（128 → 256）が [0.7, 1.3]（中：面の値の変化 h² を h で割る）。
  (A6) 最悪の場合の 1 回の切り替えのエネルギーの倍率（K⁺ = A⁺ᵀ ρH_v⁺ A⁺ と K⁻ の一般化固有値。r = 1、N = 64）：最大が [1.2, 1.9]、最小が [0.5, 0.85]
       （弱：A の記号の θ = π の値 0.786 の 2 乗 0.618 と、その逆数 1.62 から）。
  (B1) 印の遅れの効果は C に比例：N = 256 で、d_SM(C)/d_SM(C/2) が、C = 0.5 → 0.25 → 0.125 → 0.0625 の 3 つの比とも [1.5, 2.6]。B1・B2 の両方（中）。
  (B2) 遅れに対して奇：d_sym ≤ 0.5 d_SM（N = 256、4 つの C、B1・B2）（弱）。
  (B3) 格子への依存（C = 0.25、N = 128 → 256 → 512）：d_SM の次数は、B1 で [0.6, 1.4]、B2 で [1.2, 2.4]（中：帯の誤差 × C/(2k)）。
  (B4) 大きさ：N = 256・C = 0.5 で、d_SM は、M の本の誤差の最大の [0.01, 1.0] 倍（弱）。
  外れが教えること：(A1) 外れ → 定理の導出か台本の誤り。(A3)〜(A5) 外れ → 切り替えの大きさの見立ての誤り（値を記録して設計の文を直す）。
  (B1) 外れ → 印の遅れは「Δt に比例する項」にならない（比が 1 に近い：格子で決まる離散の跳びが支配。4 に近い：Δt²）。
  (B2) 外れ → 遅れへの応答が線形でない（印の離散の跳びが支配）。「中央に合わせれば 1 次の項が消える」は言えない。
  記録：S・M・E の本の誤差の最大（厳密解との差）。
実行：python design/checks/482_14_switching.py          （(A) は 1 秒未満。(B) は並列で数分：`--jobs 12`）

1 回目の結果（固定 `af187db`）：(A2)〜(A6) 当たり。**(A1) 外れ**（r = 1e3 で P の差が相対 1.2e-5・3.7e-6・9.9e-7。r = 1 は 1.3e-16）。
  **(B) は値を出す前に落ちた**（B1・N = 256・C = 0.5 で d_SM がちょうど 0 になり、0 で割った）。(B1)〜(B4) は読めていない。
  原因の候補（2 回目で確かめる）：
   (A1) 台本の作りの誤り：密度を「頂点 n/2 より左が 1、右が 1/r」と置いたので、周期の継ぎ目（頂点 n−1 と 0 の間）で、コンパクトな区間の中に
        密度の跳びが入っていた（定理の前提「区間は単相」を満たさない配置）。
   (B)  C = 0.5^j と界面の始めの位置 0.2 では、界面の格子に対する位相が 2^j 通りしか無く、印 S と M が全てのステップで一致する C がある
        （印が変わるのは、位相が 0.5 をまたぐ時だけ）。見込み (B1) は、位相が一様にばらつく場合の平均の話だった。
  この版で、0 で割らないように直した（比は inf・nan のまま出す）。**1 回目の語は「(A1) 外れ、(B1)〜(B4) 読めない」のまま。**

2 回目（`--second`。見込みは実行の前に固定）
  (A1') 密度を「軽い相は頂点 n/2 − 2 .. n/2 + 2（帯の中）、ほかは重い相」に置く（区間は単相）。U の持ち越しで P⁻ = h Σ ρ_v U_v = P⁺ が丸め
        （相対 1e-12。r = 1e3・1e6、N = 64・128・256）（強）。外れ → 定理の導出の誤り。
  (B')  界面の始めの位置を 8 通り（a0 = 0.2 + (j + 0.37)/(8N)、j = 0..7。b0 = a0 + 0.4）にして、d_SM・d_EM・d_sym・誤差を 8 通りの平均で読む（D_SM など）。
   (B1') D_SM(C)/D_SM(C/2) が、C = 0.25 → 0.125 → 0.0625 の 2 つの比とも [1.6, 2.6]（N = 256、B1・B2）（中）。0.5 → 0.25 の比は記録だけ
         （C = 0.5 は、提供側の拡散 C(1 − C)/2 の因子で、比例からずれる見込み）。
   (B2') D_sym ≤ 0.5 D_SM（N = 256、4 つの C、B1・B2）（弱）。
   (B3') D_SM の次数（C = 0.25、N = 128 → 256 → 512 の 2 つ）：B1 で [0.6, 1.4]、B2 で [1.2, 2.4]（中）。
   (B4') N = 256・C = 0.5 で、D_SM は、M の本の誤差の最大（8 通りの平均）の [0.01, 1.0] 倍（弱）。
  外れが教えること：1 回目の (B1)・(B2) の所と同じ。
実行：python design/checks/482_14_switching.py --second --jobs 12

2 回目の結果（固定 `4cc8d82`）：(A1') 当たり（1 回目の (A1) の外れは、密度の配置の作りの誤り）。(B1')・(B4') 当たり。**(B2')・(B3') 外れ**。
  1 回目の (B)（1 通りの位置。落ちないように直した版で流した）：(B1)〜(B4) の全てが外れ（d_SM が 0 の本がある。比 0.00・0.63・2.05 など）。
  (B2')：D_sym ÷ D_SM は 1.00〜1.17（線は 0.5 以下）。D_SM ≈ D_EM で、S と E の本は、M から同じ向きにずれている。固定の読みのとおり
         「遅れへの応答が線形でない。『中央に合わせれば 1 次の項が消える』は言えない」。
  (B3')：D_SM の次数（C = 0.25）は、B1 で 1.37・1.07（線の内）、B2 で 1.28・1.03（線 [1.2, 2.4] の外）。B2 でも、印の決め方への感度は h の 1 次。
  原因の候補（3 回目で確かめる）：印 `|x_f − a| ≤ k h` は、界面の格子に対する位相で、帯の面の数が 2k と 2k + 1 の間で変わる。S と E は同じ位相の並び
  （1 ステップずれるだけ）、M は別の位相の並びになる。見えていたのは「遅れ」ではなく「帯の幅の揺れ」の差、という読み。

3 回目（`--third`。見込みは実行の前に固定）：印を 2 通りで比べる。N = 256、C = 0.5・0.25・0.125・0.0625、8 通りの位置の平均（2 回目と同じ）。
   距離の印（2 回目と同じ）：`cut` ∪ {|x_f − (a + s)| ≤ k h}。
   添字の印（幅が一定）：`cut` ∪ {|i − i_I| ≤ k}、i_I = 界面の位置 a + s に最も近い面の添字（面の位置 (i + 1.5) h）。帯の面の数は、位相に依らず 2k + 1。
  (C1) 添字の印の D_SM は、距離の印の D_SM の 0.5 倍以下（C = 0.25・0.125・0.0625、B1・B2）（中）。外れ → 幅の揺れは、感度の主な原因ではない。
  (C2) 添字の印では、遅れに対して奇：D_sym ≤ 0.5 D_SM（4 つの C、B1・B2）（中〜弱）。外れ → 幅を一定にしても、中央に合わせて 1 次の項は消えない。
  (C3) 距離の印では、S と E の本はほぼ同じ：D_SE ≤ 0.5 D_SM（4 つの C、B1・B2）（中）。外れ → 「S と E は同じ位相の並び」の読みの誤り。
  記録：添字の印の D_SE、D_SM の C への比。
実行：python design/checks/482_14_switching.py --third --jobs 14

3 回目の結果（固定 `e492f8b`）：**(C1)・(C2)・(C3) の全てが外れ**。語は固定のとおり。
  (C1)：添字の印 ÷ 距離の印の D_SM は、B1 で 1.05〜1.09、B2 で 0.53〜0.70（線は 0.5 以下）→「幅の揺れは、感度の主な原因ではない」。
  (C2)：添字の印でも D_sym ÷ D_SM は 0.87〜1.10 →「幅を一定にしても、中央に合わせて 1 次の項は消えない」。
  (C3)：距離の印の D_SE は D_SM の 2.0〜2.3 倍（線は 0.5 以下）→「S と E は同じ位相の並び」の読みは誤り。
  D_SE ≈ 2 D_SM と D_sym ≈ D_SM が両立するのは、遅れに対して奇の成分と偶の成分が、別の場所に同じ大きさである場合。**機構は調べない**（設計の文の 3 節に、測れた事実だけを書く）。
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
INNER = np.array([-17.0, 308.0, 5178.0, 308.0, -17.0]) / 5760.0
R = 3


# ---------------------------------------------------------------- (A) ----------------------------------------------------------------
def j1_rows():
    """順 13 の `482_13_junction.py` の `j1_rows` と同じ（h = 1、境の頂点 0、区間の頂点 1..R）。"""
    ncol = R + 3
    nb = R * ncol
    nu = nb + R + 1
    idx = lambda r, c: (r - 1) * ncol + c                     # noqa: E731
    A, b = [], []
    for r in range(1, R + 1):
        for k in (0, 1):
            row = np.zeros(nu)
            for c in range(ncol):
                row[idx(r, c)] = float(c) ** k
            row[nb + r - 1] = -float(r) ** k
            A.append(row)
            b.append(0.0)
    for c in range(ncol):
        fix = sum(INNER[c - r + 2] for r in range(R + 1, R + 5) if abs(c - r) <= 2)
        row = np.zeros(nu)
        for r in range(1, R + 1):
            row[idx(r, c)] = 1.0
        if c == 0:
            row[-1] = 1.0
        A.append(row)
        b.append(1.0 - fix)
    A, b = np.array(A), np.array(b)
    x0 = np.zeros(nu)
    for r in range(1, R + 1):
        for o in range(-2, 3):
            if 0 <= r + o < ncol:
                x0[idx(r, r + o)] = INNER[o + 2]
    x0[nb:] = 1.0
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
    x = x0 + dx
    return x[:nb].reshape(R, ncol), x[nb:nb + R], float(x[-1])


def build(n, lo, hi):
    h = 1.0 / n
    A = np.zeros((n, n))
    hv = np.ones(n)
    for r in range(n):
        for c, k in zip(INNER, (-2, -1, 0, 1, 2)):
            A[r, (r + k) % n] = c
    for r in range(lo, hi + 1):
        A[r, :] = 0.0
        A[r, r] = 1.0
    B, hvr, hv0 = j1_rows()
    for r in range(1, R + 1):
        A[hi + r, :] = 0.0
        A[lo - r, :] = 0.0
        for c in range(R + 3):
            A[hi + r, (hi + c) % n] = B[r - 1, c] / hvr[r - 1]
            A[lo - r, (lo - c) % n] = B[r - 1, c] / hvr[r - 1]
        hv[hi + r] = hv[lo - r] = hvr[r - 1]
    hv[hi] = hv[lo] = hv0
    return A, np.linalg.inv(A), hv * h


def part_a2():
    """2 回目：軽い相は帯の中（頂点 n/2 − 2 .. n/2 + 2）だけ。区間は単相。"""
    worst = 0.0
    print("(A1') 軽い相を帯の中に置いた配置（区間は単相）")
    for r in (1e3, 1e6):
        for n in (64, 128, 256):
            h = 1.0 / n
            y = np.arange(n) * h
            u = np.sin(2 * np.pi * (y - 0.1)) * np.exp(np.cos(2 * np.pi * (y - 0.3)))
            j = np.arange(n)
            rho = np.where((j >= n // 2 - 2) & (j <= n // 2 + 2), 1.0 / r, 1.0)
            Am, Tm, Hm = build(n, n // 2 - 6, n // 2 + 6)
            Ap, Tp, Hp = build(n, n // 2 - 5, n // 2 + 7)
            U = Tm @ u
            up = Ap @ U
            Pm, PU, Pp = float((rho * Hm * u).sum()), float(h * (rho * U).sum()), float((rho * Hp * up).sum())
            scale = float(h * np.abs(rho * U).sum())
            worst = max(worst, abs(Pm - PU) / scale, abs(Pp - PU) / scale)
            print("    r = %-7g N = %3d：P⁻ − hΣρU = %.1e  P⁺ − hΣρU = %.1e（相対）" % (r, n, abs(Pm - PU) / scale, abs(Pp - PU) / scale))
    ok = worst <= 1e-12
    print("  (A1') %s" % ("当たり" if ok else "外れ"))
    return {"A1'": ok}


def part_a():
    hit = {}
    rows = {}
    for r in (1.0, 1e3):
        for n in (64, 128, 256):
            h = 1.0 / n
            y = np.arange(n) * h
            u = np.sin(2 * np.pi * (y - 0.1)) * np.exp(np.cos(2 * np.pi * (y - 0.3)))
            rho = np.where(np.arange(n) < n // 2, 1.0, 1.0 / r)   # 1 回目の配置（作りの誤り：周期の継ぎ目で区間の中に密度の跳び。記録のため残す）
            Am, Tm, Hm = build(n, n // 2 - 6, n // 2 + 6)
            Ap, Tp, Hp = build(n, n // 2 - 5, n // 2 + 7)
            U = Tm @ u
            up = Ap @ U
            Pm, PU, Pp = float((rho * Hm * u).sum()), float(h * (rho * U).sum()), float((rho * Hp * up).sum())
            scale = float(h * np.abs(rho * U).sum())
            Em, Ep = 0.5 * float((rho * Hm * u * u).sum()), 0.5 * float((rho * Hp * up * up).sum())
            dl = lambda v: np.roll(v, -1) - v                 # noqa: E731
            rows[(r, n)] = dict(
                idU=max(abs(Pm - PU), abs(Pp - PU)) / scale,
                idH=float(max(np.abs(Hm - h * Tm.T @ np.ones(n)).max(), np.abs(Hp - h * Tp.T @ np.ones(n)).max()) / h),
                dPu=abs(float((rho * (Hp - Hm) * u).sum())) / scale,
                du=float(np.abs(up - u).max()), nchg=int((np.abs(up - u) > 1e-12 * np.abs(u).max()).sum()),
                dE=abs(Ep - Em), divu=float(np.abs(dl(Tp @ u - Tm @ u)).max() / h))
    od = lambda key, r: float(np.log2(rows[(r, 128)][key] / rows[(r, 256)][key]))   # noqa: E731
    print("(A) 帯の印が 1 セル動いた時（N = 64・128・256）")
    for r in (1.0, 1e3):
        print("  密度比 %g" % r)
        for n in (64, 128, 256):
            q = rows[(r, n)]
            print("    N = %3d：H_v − hTᵀ1 = %.1e  U 持ち越しの P の差 = %.1e ｜ u 持ち越しの P の変化 = %.2e ｜ max|u⁺ − u⁻| = %.3e（%d 点） ｜ |ΔE| = %.3e ｜ u 持ち越しの発散 = %.3e"
                  % (n, q["idH"], q["idU"], q["dPu"], q["du"], q["nchg"], q["dE"], q["divu"]))
        print("    次数（128 → 256）：max|u⁺ − u⁻| %.2f、|ΔE| %.2f、u 持ち越しの発散 %.2f" % (od("du", r), od("dE", r), od("divu", r)))
    hit["A1"] = all(q["idU"] <= 1e-12 for q in rows.values())
    hit["A2"] = all(q["dPu"] > 1e-10 for q in rows.values())
    hit["A3"] = all(1.7 <= od("du", r) <= 2.3 for r in (1.0, 1e3)) and all(q["nchg"] <= 20 for q in rows.values())
    hit["A4"] = all(od("dE", r) >= 2.7 for r in (1.0, 1e3))
    hit["A5"] = all(0.7 <= od("divu", r) <= 1.3 for r in (1.0, 1e3))
    n = 64
    Am, _, Hm = build(n, n // 2 - 6, n // 2 + 6)
    Ap, _, Hp = build(n, n // 2 - 5, n // 2 + 7)
    Km, Kp = Am.T @ (Hm[:, None] * Am), Ap.T @ (Hp[:, None] * Ap)
    L = np.linalg.cholesky(Km)
    ev = np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, Kp).T))
    hit["A6"] = 1.2 <= ev.max() <= 1.9 and 0.5 <= ev.min() <= 0.85
    print("  最悪の場合の 1 回の切り替えのエネルギーの倍率（N = 64、r = 1）：最小 %.3f、最大 %.3f（1 から 1e-6 以上離れた固有値は %d 個）"
          % (ev.min(), ev.max(), int((np.abs(ev - 1.0) > 1e-6).sum())))
    print("  " + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))
    return hit


# ---------------------------------------------------------------- (B) ----------------------------------------------------------------
GC = None


def _load():
    global GC
    if GC is None:
        spec = importlib.util.spec_from_file_location("gc", HERE.parent.parent / "prototypes" / "h1" / "g6_coupling.py")
        GC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(GC)
        GC.load(str(HERE))
    return GC


def run_b(args):
    n, C, kind_band, mask, off = args[:5]
    mkind = args[5] if len(args) > 5 else "metric"
    gc = _load()
    M = gc.M
    k, ratio, travel = 4, 1e3, 0.375
    h = 1.0 / n
    a0 = 0.2 + off * h
    b0 = a0 + 0.4
    steps = int(round(travel * n / C))
    assert abs(steps * C - travel * n) < 1e-9, "終わりの時刻が一致しない"
    w = M.A2.exact("dual", lambda x: M.smooth(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    s = {"S": 0.0, "M": 0.5 * C * h, "E": C * h}[mask]
    for _ in range(steps):
        G = M.geom2("dual", n, ratio, C, a, b)
        if mkind == "metric":
            band = gc.band_mask(G, n, a + s, b + s, k)
        else:                                                   # 添字の印：幅が一定（2k + 1 面）
            idx = np.arange(n)
            band = G["cut"].copy()
            for pos in (a + s, b + s):
                iI = int(np.round(pos / h - 1.5))
                dd = np.abs(idx - iI) % n
                band |= np.minimum(dd, n - dd) <= k
        wh = gc.carried(w, G, C, n, band, kind_band)
        mm, out = G["mm"], G["out"]
        w = (mm * w - out * wh + np.roll(out * wh, 1)) / (mm - out + np.roll(out, 1))
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    tr = steps * C * h
    ex = M.A2.exact("dual", lambda x: M.smooth(x - tr, a0), n, ratio, a0 + tr, b0 + tr)
    return args, w, float(np.abs(w - ex).max()), tr


def part_b(jobs, offsets=(0.0,), tag=""):
    from concurrent.futures import ProcessPoolExecutor
    cases = [(256, C, kb) for C in (0.5, 0.25, 0.125, 0.0625) for kb in ("B1", "B2")] + [(n, 0.25, kb) for n in (128, 512) for kb in ("B1", "B2")]
    todo = [(n, C, kb, m, off) for (n, C, kb) in cases for m in "SME" for off in offsets]
    with ProcessPoolExecutor(jobs) as ex:
        res = {a: (w, e, tr) for a, w, e, tr in ex.map(run_b, todo, chunksize=2)}
    ends = {round(v[2], 12) for v in res.values()}
    print("(B%s) 帯の印の位置（S：始め、M：中央、E：終わり）。界面の始めの位置 %d 通りの平均。終わりの時刻（並進の距離）は全ての本で %s" % (tag, len(offsets), sorted(ends)))
    assert len(ends) == 1
    d = {}
    for (n, C, kb) in cases:
        acc = dict(SM=[], EM=[], sym=[], eS=[], eM=[], eE=[])
        for off in offsets:
            w = res[(n, C, kb, "M", off)][0]
            wS, wE = res[(n, C, kb, "S", off)][0], res[(n, C, kb, "E", off)][0]
            acc["SM"].append(float(np.abs(wS - w).max()))
            acc["EM"].append(float(np.abs(wE - w).max()))
            acc["sym"].append(float(np.abs(0.5 * (wS + wE) - w).max()))
            for m in "SME":
                acc["e" + m].append(res[(n, C, kb, m, off)][1])
        d[(n, C, kb)] = {k_: float(np.mean(v)) for k_, v in acc.items()}
        d[(n, C, kb)]["zero"] = int(sum(1 for v in acc["SM"] if v == 0.0))
    div = lambda a, b: a / b if b != 0.0 else (float("nan") if a == 0.0 else float("inf"))   # noqa: E731
    hit = {"B1" + tag: True, "B2" + tag: True, "B3" + tag: True, "B4" + tag: True}
    for kb in ("B1", "B2"):
        print("  %s、N = 256" % kb)
        for C in (0.5, 0.25, 0.125, 0.0625):
            q = d[(256, C, kb)]
            print("    C = %-6g d_SM = %.3e（0 の本 %d）  d_EM = %.3e  d_sym = %.3e（÷ d_SM = %.2f） ｜ 誤差の最大 S %.3e  M %.3e  E %.3e"
                  % (C, q["SM"], q["zero"], q["EM"], q["sym"], div(q["sym"], q["SM"]), q["eS"], q["eM"], q["eE"]))
            hit["B2" + tag] &= bool(q["sym"] <= 0.5 * q["SM"] and q["SM"] > 0.0)
        rat = [div(d[(256, C, kb)]["SM"], d[(256, C / 2, kb)]["SM"]) for C in (0.5, 0.25, 0.125)]
        if tag:
            hit["B1" + tag] &= all(1.6 <= x <= 2.6 for x in rat[1:])
        else:
            hit["B1" + tag] &= all(1.5 <= x <= 2.6 for x in rat)
        o = [float(np.log2(div(d[(n, 0.25, kb)]["SM"], d[(2 * n, 0.25, kb)]["SM"]))) if d[(n, 0.25, kb)]["SM"] > 0 and d[(2 * n, 0.25, kb)]["SM"] > 0 else float("nan") for n in (128, 256)]
        lo, hi = (0.6, 1.4) if kb == "B1" else (1.2, 2.4)
        hit["B3" + tag] &= all(lo <= x <= hi for x in o)
        q = d[(256, 0.5, kb)]
        hit["B4" + tag] &= bool(0.01 <= div(q["SM"], q["eM"]) <= 1.0)
        print("    d_SM(C)/d_SM(C/2)：%s ｜ d_SM の次数（C = 0.25、N = 128 → 256 → 512）：%s（値 %s） ｜ d_SM ÷ M の誤差（C = 0.5）= %.3f"
              % ("・".join("%.2f" % x for x in rat), "・".join("%.2f" % x for x in o),
                 "・".join("%.3e" % d[(n, 0.25, kb)]["SM"] for n in (128, 256, 512)), div(q["SM"], q["eM"])))
    print("  " + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))
    return hit


def part_c(jobs):
    from concurrent.futures import ProcessPoolExecutor
    offsets = tuple((j + 0.37) / 8.0 for j in range(8))
    Cs = (0.5, 0.25, 0.125, 0.0625)
    todo = [(256, C, kb, m, off, mk) for C in Cs for kb in ("B1", "B2") for m in "SME" for off in offsets for mk in ("metric", "index")]
    with ProcessPoolExecutor(jobs) as ex:
        res = {a: (w, e, tr) for a, w, e, tr in ex.map(run_b, todo, chunksize=2)}
    ends = {round(v[2], 12) for v in res.values()}
    assert len(ends) == 1
    print("(C) 印の作り 2 通り（距離の印・添字の印）。N = 256、8 通りの位置の平均。終わりの時刻は全ての本で %s" % sorted(ends))
    d = {}
    for C in Cs:
        for kb in ("B1", "B2"):
            for mk in ("metric", "index"):
                acc = dict(SM=[], EM=[], SE=[], sym=[], eM=[])
                for off in offsets:
                    wS, wM, wE = (res[(256, C, kb, m, off, mk)][0] for m in "SME")
                    acc["SM"].append(float(np.abs(wS - wM).max()))
                    acc["EM"].append(float(np.abs(wE - wM).max()))
                    acc["SE"].append(float(np.abs(wS - wE).max()))
                    acc["sym"].append(float(np.abs(0.5 * (wS + wE) - wM).max()))
                    acc["eM"].append(res[(256, C, kb, "M", off, mk)][1])
                d[(C, kb, mk)] = {k_: float(np.mean(v)) for k_, v in acc.items()}
    div = lambda a, b: a / b if b != 0.0 else (float("nan") if a == 0.0 else float("inf"))   # noqa: E731
    hit = {"C1": True, "C2": True, "C3": True}
    for kb in ("B1", "B2"):
        print("  %s" % kb)
        for C in Cs:
            qm, qi = d[(C, kb, "metric")], d[(C, kb, "index")]
            print("    C = %-6g 距離：D_SM %.3e  D_SE %.3e  D_sym %.3e  誤差 %.3e ｜ 添字：D_SM %.3e  D_SE %.3e  D_sym %.3e  誤差 %.3e ｜ 添字 ÷ 距離 = %.2f"
                  % (C, qm["SM"], qm["SE"], qm["sym"], qm["eM"], qi["SM"], qi["SE"], qi["sym"], qi["eM"], div(qi["SM"], qm["SM"])))
            if C <= 0.25:
                hit["C1"] &= bool(qi["SM"] <= 0.5 * qm["SM"])
            hit["C2"] &= bool(qi["sym"] <= 0.5 * qi["SM"] and qi["SM"] > 0.0)
            hit["C3"] &= bool(qm["SE"] <= 0.5 * qm["SM"])
        print("    添字の印の D_SM(C)/D_SM(C/2)：%s ｜ D_sym(C)/D_sym(C/2)：%s"
              % ("・".join("%.2f" % div(d[(C, kb, "index")]["SM"], d[(C / 2, kb, "index")]["SM"]) for C in Cs[:3]),
                 "・".join("%.2f" % div(d[(C, kb, "index")]["sym"], d[(C / 2, kb, "index")]["sym"]) for C in Cs[:3])))
    print("  " + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))
    return hit


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 12
    if "--third" in sys.argv:
        hit = part_c(jobs)
    elif "--second" in sys.argv:
        hit = part_a2()
        hit.update(part_b(jobs, offsets=tuple((j + 0.37) / 8.0 for j in range(8)), tag="'"))
    else:
        hit = part_a()
        if "--a-only" not in sys.argv:
            hit.update(part_b(jobs))
    print("まとめ：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))
