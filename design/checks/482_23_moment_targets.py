"""#482 順 23（順 19 の決め手）：切れたセルをまたぐ列の和・1 次のモーメントの「目標」を、相ごとの片側の求積で高次に作れるか。
2 次元・周期の静的な模型（射影 1 回。ソルバーは動かさない）。

配置  斜めの平らな界面 2 本：z = a x + b y（mod 1）、(a, b) = (1, 2)、界面は z = 0.25・0.75。重い相（密度 1）は 0.25 ≤ z < 0.75、軽い相は 1/r。
      界面は格子にそろわない（y の列ごとに、セルの中の違う位置を横切る：階段）。
正しい場  平行なせん断 u = b w(z)、v = −a w(z)。w は連続で、界面で傾きが跳ぶ（折れ）。離散の値は ψ = Ψ(z)（Ψ′ = w）の頂点の差：
      面の値 = 面の辺の上の w の平均（切れた面では、2 つの相の部分の厳密な積分）。離散の発散は厳密に 0（射影で変わらない）。
帯    y の列（x を固定）ごとに、界面の横切る点から ±2 セル以内の面（u の面・v の面）。帯の面に、大きさ c₀h の、同じ符号の誤差を足す（帯は 1 次）。
目標  列・横切る点・側ごとに、**帯の外の、その相の面の値 d + 1 個**から、w の多項式（次数 d = 3）を当てはめ（面の辺の平均が合うように）、帯の面の値を
      「界面の位置 ξ~ で分けた、2 つの多項式の辺の平均」で作る（相ごとの片側の求積）。**正しい場も、足した誤差も、使わない。**
直し  none：何もしない。M0：列の和（0 次）を目標に合わせる（差を、切れていない帯の面に同じ量ずつ）。M1：0 次と 1 次を合わせる（最小ノルム）。
      R：帯の面を全て目標に置き換える（参考）。
読む量  射影（密度比 1 は FFT、1e3 は疎な直接法）の後の、界面から物理の距離 1/32・1/16 以上の面の誤差の最大。N = 64・128・256・512。
      界面の位置の誤差つき：目標を作る時の ξ~ = ξ + δ（δ は物理の距離で 8h²）。
(G) 密度の場の位置の誤差：発散のある滑らかな場を、正しい密度の場と、界面を法線の向きに δ = 8h² ずらした密度の場で射影した差（内部）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 正しい場の離散の発散が丸め。密度比 1e3 の射影で変わらない（相対 1e-9）。
    (T2) 誤差を足さない場に対する目標の誤差（帯の面の、目標 − 正しい値の最大。ξ~ = ξ）：次数（128 → 256）が 3.5 以上（d = 3 の当てはめの確かめ）。
    (T3) R（全て置き換え）は、誤差を足した場からでも、(T2) と同じ値を返す（目標が、帯の値を使っていないこと。差 1e-12）。
    (T4) 読む行の全ての組が有限の値で通る（値は出さない。N = 64）。
  〔最初の `--tools` は (T4) で落ちた：内部の領域を「界面から 1/8 以上」と置いたが、層の半分の厚さが 0.112 で、その領域が空だった（作りの誤り）。
    1/32・1/16 に直した。見込みの固定の前。〕
  1 段目の記録（直した後）：(T1) 発散 0、射影での変化 0。(T2) 目標の誤差 9.57e-03・7.27e-04（次数 3.72）。(T3) 誤差を足した場からも同じ値（9.569269e-03）。(T4) 有限。

2 段目の見込み（道具の行のコミット `a44bb09` の後、実行の前に固定）。次数は、隣り合う格子の全ての組（64 → 512）・2 つの距離で読む。密度比 1 と 1e3 の両方
  (K1) none：内部の次数 [1.7, 2.3]（中：帯の次数 1 に + 1）。
  (K2) M0（列の和だけ合わせる）：[2.6, 3.4]（中）。
  (K3) M1（列の和と 1 次のモーメント）：3.4 以上（中〜弱：斜めの階段・密度比 1e3 でも、目標が片側の求積で作れる）。
  (K4) M1、目標を作る時の界面の位置に 8h² の誤差：3.4 以上（中：速度は界面で連続なので、位置の誤差は 2 乗でしか効かない）。
  (K5) (G) 密度の場の界面の位置を 8h² ずらした時の、射影の後の内部の差：次数 [1.5, 2.5]（中〜強：解は、密度の場の界面の位置に 1 次で依る）。
  外れが教えること：(K2)・(K3) 外れ → 斜めの階段か密度の跳びで、片側の求積の目標が高次にならない／列の取り方が足りない：順 19 の候補 (A) は、この配置で不成立の側。
  (K4) 外れ → 目標は界面の位置の精度に 1 次で依る：2 次の界面の表し方では使えない。(K5) が 3 以上 → 密度の場の位置の誤差は、内部に弱くしか効かない。

2 段目の結果（固定 `3de9e9b`）：**(K1)〜(K5) の全てが外れ**（語は固定のとおり）。中身は 3 種類：
  (a) 最も粗い組（N = 64 → 128）だけが線の外：none の次数 2.46・2.41（線 2.3）。直した形の N = 64 の値は漸近の外（次数 2.2〜6.9）。
  (b) 密度比 1：M0・M1・R とも、N = 128 以上の組で 4.51〜4.90（(K2) の線 [2.6, 3.4] より高い。3 つとも同じ床 6.1e-08〜6.5e-08〔N = 512〕= 目標の精度）。
      界面の位置の誤差 8h² つきの M1 も 4.51〜4.87。
  (c) **密度比 1e3：M0・M1（相をまたいだ列の和）は 1.74〜1.98**（誤差は none の 1/18）。R（全て置き換え）は 4.55〜4.90。
      → 目標そのものは密度比 1e3 でも高次。足りないのは「相をまたいだ和」の方：射影の重み G𝒢_ρ が界面で跳ぶので、相ごとの和が要る（設計の文の読みどおり）。
  (d) (K5)：差の次数 1.00〜1.09 で、ずらす量（2h²・8h²・32h²）に依らない。**台本の作りの誤り**：面の中心がちょうど界面の線の上に乗る配置（z = 0.25・0.75 が格子の点）で、
      どんな小さいずれでも N 個の面の相が反転していた。面の中心で相を決める階段状の密度は、界面の位置を h の程度しか表さない、という事実の記録でもある。

3 段目（`--second`。見込みは実行の前に固定）。次数は N = 128 → 256 → 512 の組で読む（N = 64 は記録だけ：2 段目で漸近の外と分かった）
  PM0：相ごと（面の中心が界面のどちら側か）に、列の和を目標に合わせる（差を、その側の切れていない帯の面に同じ量ずつ）。PM1：相ごとに 0 次と 1 次。
  (G′)：面の密度を、面の双対のセルの中の重い相の面積の割合（厳密な式）から作る（幾何の質量）。界面を法線の向きに 8h² ずらした密度との、射影の後の差。
  (L1) none：[1.7, 2.3]（強）。
  (L2) PM0：密度比 1・1e3 とも 3.4 以上（中：相ごとの 0 次が合えば、残る 1 次のモーメントは階段の位相で符号が入れ替わり、内部に届かない）。
  (L3) PM0、目標を作る時の界面の位置に 8h² の誤差：密度比 1・1e3 とも 3.4 以上（中〜弱）。
  (L4) (G′)：次数 [1.5, 2.5]（中：解は、密度の場の界面の位置に 1 次で依る）。
  外れが教えること：(L2) が密度比 1e3 だけ外れ → 相ごとの和でも足りない（切れた面の扱い）。(L3) 外れ → 界面の位置の精度が 1 次で効く。
  (L4) が 3 以上 → 幾何の質量なら、位置の誤差は内部に弱くしか効かない。1 に近い → 幾何の質量でも h の程度の不確かさが残る。
  3 段目の道具の行（`--second-tools`。見込み (L1)〜(L4) は、道具の行を流す前に書き、道具の行の記録と同じコミット `a83bea0` で、読む行の前に固定した）：
    (T5) 幾何の密度の平均 0.5005（厳密）、密度比 1 で一様、範囲 [0.001, 1]：当たり。(T6) PM0・PM1 が通る、誤差を足さない場への変化 3.18e-02（目標の誤差 4.54e-02、N = 64）：当たり。
  3 段目の結果（固定 `a83bea0`）：(L1)・(L4) 当たり。**(L2)・(L3) 外れ**（密度比 1e3）。
    密度比 1：PM0 4.02〜4.38、PM1 4.56〜5.34、位置の誤差つきの PM0 3.99〜4.34（N = 128 以上の組）。
    **密度比 1e3：PM0 1.72〜1.96、PM1 1.66〜1.95、位置の誤差つきの PM0 1.74〜1.96**（相ごとの和でも 2 次のまま。誤差は none の 1/16〜1/20）。
    (G′) 幾何の密度の位置のずれ 8h²：次数 2.11〜2.19。N = 512 で差 2.86e-03（ずれ 3.05e-05：内部の解は、界面の位置 1 あたり約 94 変わる。場の大きさは 14.6）。
  切り分け（見込み無し。`--diag`）：PM1 の次数（N = 128 → 256）は、階段状の密度で 1.63（密度比 10）・1.70（1e3）、幾何の密度で 3.03・2.33。
    全て置き換え（R）は、どの密度の作り・密度比でも 4.63〜4.69。→ 密度が跳ぶと、和が 0 の誤差でも内部に届く。効くのは、帯の値そのものを点ごとに目標に合わせた時だけ。
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

A_, B_ = 1, 2
XI = (0.25, 0.75)
NORM = float(np.hypot(A_, B_))
DEG = 3
KB = 2.0
DELTAS = (1.0 / 32, 1.0 / 16)      # 界面からの物理の距離（層の半分の厚さは 0.25/√5 = 0.112 なので、1/8 は取れない）


# ----------------------------------------------------------- 正しい場 -----------------------------------------------------------
def _w_raw(z):
    z = np.mod(z, 1.0)
    s = np.sin(2 * np.pi * z) + 0.3 * np.cos(4 * np.pi * z)
    inside = (z >= XI[0]) & (z < XI[1])
    zo = np.where(z < XI[0], z + 1.0, z)                      # 外の区間 [0.75, 1.25)
    k = np.where(inside, 6.0 * (z - XI[0]) * (XI[1] - z), -3.0 * (zo - XI[1]) * (XI[0] + 1.0 - zo))
    return s + k


_MEAN = 0.0625                                               # ∫_0^1 w_raw = 6 (0.5³/6) − 3 (0.5³/6)（閉じた値）


def _psi0(z):
    """∫_0^z (w_raw − 平均) の閉じた式（z ∈ [0, 1.25)）。"""
    def prim_s(t):
        return -np.cos(2 * np.pi * t) / (2 * np.pi) + 0.3 * np.sin(4 * np.pi * t) / (4 * np.pi)

    def prim_in(t):                                           # ∫ 6 (t − α)(β − t)
        a, b = XI
        return 6.0 * (-(t**3) / 3.0 + (a + b) * t**2 / 2.0 - a * b * t)

    def prim_out(t):                                          # ∫ −3 (t − β)(α + 1 − t)、t ∈ [β, α + 1]
        a, b = XI[1], XI[0] + 1.0
        return -3.0 * (-(t**3) / 3.0 + (a + b) * t**2 / 2.0 - a * b * t)

    z = np.asarray(z, float)
    out = prim_s(z) - prim_s(0.0) - _MEAN * z
    # 折れの部分：[0, α) は「外」の区間の続き（t = z + 1）、[α, β) は中、[β, 1) は外
    k0 = prim_out(np.minimum(z, XI[0]) + 1.0) - prim_out(1.0)
    k1 = prim_in(np.clip(z, XI[0], XI[1])) - prim_in(XI[0])
    k2 = prim_out(np.clip(z, XI[1], 1.0 + XI[0])) - prim_out(XI[1])
    return out + k0 + k1 + k2


_I1 = float(_psi0(np.array(1.0)))


def Psi(z):
    """Ψ(z) = ∫_0^z w（w は平均 0 に直した物）。実数の z。"""
    z = np.asarray(z, float)
    f = np.floor(z)
    return f * _I1 + _psi0(z - f)


def true_field(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")           # 頂点 (i h, j h)
    z = A_ * X + B_ * Y
    u = (Psi(z + B_ * h) - Psi(z)) / h                        # 面 (i h, [j h, (j+1) h])
    v = -(Psi(z + A_ * h) - Psi(z)) / h                       # 面 ([i h, (i+1) h], j h)
    return u, v


# ----------------------------------------------------------- 射影 -----------------------------------------------------------
def project(u, v):
    n = u.shape[0]
    h = 1.0 / n
    div = (np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h
    k = 2.0 * np.pi * np.fft.fftfreq(n)
    lam = (2.0 * np.cos(k)[:, None] - 2.0 + 2.0 * np.cos(k)[None, :] - 2.0) / h**2
    lam[0, 0] = 1.0
    ph = np.fft.fft2(div) / lam
    ph[0, 0] = 0.0
    phi = np.fft.ifft2(ph).real
    return u - (phi - np.roll(phi, 1, 0)) / h, v - (phi - np.roll(phi, 1, 1)) / h


def project_rho(u, v, ru, rv):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    n = u.shape[0]
    h = 1.0 / n
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    for coef, ax in ((1.0 / ru / h**2, 0), (1.0 / rv / h**2, 1)):
        lo = np.roll(idx, 1, ax)
        for a, b in ((idx, lo), (lo, idx)):
            rows += [a.ravel(), a.ravel()]
            cols += [a.ravel(), b.ravel()]
            vals += [-coef.ravel(), coef.ravel()]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tolil()
    div = ((np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h).ravel()
    L[0, :] = 0.0
    L[0, 0] = 1.0
    div[0] = 0.0
    phi = spl.spsolve(L.tocsc(), div).reshape(n, n)
    return u - (phi - np.roll(phi, 1, 0)) / h / ru, v - (phi - np.roll(phi, 1, 1)) / h / rv


def face_z(n):
    """面の中心の z（mod 1）：u の面、v の面。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return np.mod(A_ * X + B_ * (Y + 0.5 * h), 1.0), np.mod(A_ * (X + 0.5 * h) + B_ * Y, 1.0)


def density(n, ratio, shift=0.0):
    """面の中心の相で決めた面の密度。shift：界面を法線の向きにずらす物理の距離（重い相の層が両側に shift だけ広がる）。"""
    out = []
    for zc in face_z(n):
        heavy = (zc >= XI[0] - shift * NORM) & (zc < XI[1] + shift * NORM)
        out.append(np.where(heavy, 1.0, 1.0 / ratio))
    return out


def _area_below(c, m1, m2):
    """単位の正方形（辺 m1・m2 の向きに伸ばした座標）で、m1 x + m2 y ≤ c の面積の割合。"""
    p = lambda t: np.maximum(t, 0.0) ** 2                       # noqa: E731
    return np.clip((p(c) - p(c - m1) - p(c - m2) + p(c - m1 - m2)) / (2.0 * m1 * m2), 0.0, 1.0)


def density_geo(n, ratio, shift=0.0):
    """面の双対のセル（面を中心にした h × h）の中の、重い相の面積の割合から作る面の密度（幾何の質量 ÷ 体積）。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    lo, hi = XI[0] - shift * NORM, XI[1] + shift * NORM
    for x0, y0 in ((X - 0.5 * h, Y), (X, Y - 0.5 * h)):          # u の面・v の面の双対のセルの左下
        z0 = A_ * x0 + B_ * y0
        zf = z0 - np.floor(z0)
        frac = np.zeros_like(z0)
        for m in (-1, 0, 1, 2):
            frac += _area_below(hi + m - zf, A_ * h, B_ * h) - _area_below(lo + m - zf, A_ * h, B_ * h)
        out.append(1.0 / ratio + (1.0 - 1.0 / ratio) * frac)
    return out


def dist_phys(n):
    out = []
    for zc in face_z(n):
        d = np.minimum(np.abs(np.mod(zc - XI[0] + 0.5, 1.0) - 0.5), np.abs(np.mod(zc - XI[1] + 0.5, 1.0) - 0.5))
        out.append(d / NORM)
    return out


# ----------------------------------------------------------- 帯・目標・直し -----------------------------------------------------------
def _avg_mono(z0, z1, m):
    return (z1 ** (m + 1) - z0 ** (m + 1)) / ((m + 1) * (z1 - z0))


def _fit(z0s, L, vals):
    """辺の平均が vals に合う、次数 DEG の多項式の係数。"""
    Mx = np.array([[_avg_mono(z0, z0 + L, m) for m in range(DEG + 1)] for z0 in z0s])
    return np.linalg.solve(Mx, vals)


def _target(c_lo, c_hi, z0, z1, cut):
    """[z0, z1] の辺の平均：ζ < cut は c_lo、ζ > cut は c_hi の多項式。"""
    tot = 0.0
    if z0 < cut:
        zb = min(z1, cut)
        tot += sum(c * (zb ** (m + 1) - z0 ** (m + 1)) / (m + 1) for m, c in enumerate(c_lo))
    if z1 > cut:
        za = max(z0, cut)
        tot += sum(c * (z1 ** (m + 1) - za ** (m + 1)) / (m + 1) for m, c in enumerate(c_hi))
    return tot / (z1 - z0)


def groups(n):
    """列（i）・横切る点ごとの、帯の面の組。返り値：(成分, i, 面の添字の並び j, ζ0 の並び, L, 切れた面の印, 当てはめに使う面〔下・上〕)。"""
    h = 1.0 / n
    out = []
    for comp, L in (("u", 1.0), ("v", A_ / B_)):
        for i in range(n):
            for xi in XI:
                for m in range(-1, B_ + 2):
                    Js = (xi + m - A_ * i * h) / (B_ * h)        # 横切る点の、面の添字（実数）：ζ0 = j − Js
                    if not (0.0 <= Js < n):
                        continue
                    js = [j for j in range(int(np.floor(Js)) - 4, int(np.floor(Js)) + 5) if abs(j - Js + 0.5 * L) <= KB + 1e-12]
                    z0 = np.array([j - Js for j in js])
                    cutm = (z0 < -1e-12) & (z0 + L > 1e-12)
                    lo = [js[0] - 1 - q for q in range(DEG + 1)]
                    hi = [js[-1] + 1 + q for q in range(DEG + 1)]
                    out.append((comp, i, np.array(js), z0, L, cutm, np.array(lo), np.array(hi), Js))
    return out


def corrupt(n, u, v, c0=2.0):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    eu = c0 * h * (1.0 + 0.5 * np.cos(2 * np.pi * X)) * (0.8 + 0.3 * np.sin(2 * np.pi * (Y + 0.5 * h)))
    ev = c0 * h * (0.6 + 0.4 * np.sin(2 * np.pi * (X + 0.5 * h) + 1.0))
    mu, mv = np.zeros((n, n), bool), np.zeros((n, n), bool)
    for comp, i_, js, z0, L, cutm, lo, hi, Js in groups(n):
        (mu if comp == "u" else mv)[i_, js % n] = True
    return u + eu * mu, v + ev * mv, mu, mv


def correct(n, u, v, mode, dxi=0.0):
    """mode：none・M0・M1・R。dxi：目標を作る時の界面の位置の誤差（物理の距離）。帯の面の、目標との差の最大も返す。"""
    h = 1.0 / n
    u, v = u.copy(), v.copy()
    dz = dxi * NORM / (B_ * h)                                   # ζ の単位
    terr = 0.0
    tgt_all = []
    for comp, i_, js, z0, L, cutm, lo, hi, Js in groups(n):
        f = u if comp == "u" else v
        zs = z0 - dz                                             # 界面の見積もり ξ~ = ξ + δ から測った座標
        c_lo = _fit(lo - Js - dz, L, f[i_, lo % n])
        c_hi = _fit(hi - Js - dz, L, f[i_, hi % n])
        tgt = np.array([_target(c_lo, c_hi, a, a + L, 0.0) for a in zs])
        tgt_all.append((comp, i_, js, tgt))
        cur = f[i_, js % n]
        if mode == "R":
            f[i_, js % n] = tgt
        elif mode in ("PM0", "PM1"):
            pc = z0 + 0.5 * L
            for side in (pc < 0.0, pc >= 0.0):
                free = side & ~cutm
                if not free.any():
                    continue
                d0 = float((tgt - cur)[side].sum())
                if mode == "PM0" or free.sum() < 2:
                    delta = np.full(int(free.sum()), d0 / free.sum())
                else:
                    d1 = float(((tgt - cur) * pc)[side].sum())
                    Bm = np.vstack([np.ones(int(free.sum())), pc[free]])
                    delta = Bm.T @ np.linalg.solve(Bm @ Bm.T, np.array([d0, d1]))
                f[i_, (js % n)[free]] = cur[free] + delta
        elif mode in ("M0", "M1"):
            free = ~cutm
            p = (z0 + 0.5 * L)[free]
            d0 = float((tgt - cur).sum())
            if mode == "M0":
                delta = np.full(p.size, d0 / p.size)
            else:
                d1 = float(((tgt - cur) * (z0 + 0.5 * L)).sum())
                Bm = np.vstack([np.ones(p.size), p])
                delta = Bm.T @ np.linalg.solve(Bm @ Bm.T, np.array([d0, d1]))
            idx = (js % n)[free]
            f[i_, idx] = cur[free] + delta
    return u, v, tgt_all


def interior_error(n, u, v, ut, vt, ratio):
    if ratio == 1.0:
        pu, pv = project(u, v)
    else:
        ru, rv = density(n, ratio)
        pu, pv = project_rho(u, v, ru, rv)
    du, dv = dist_phys(n)
    eu, ev = np.abs(pu - ut), np.abs(pv - vt)
    return [float(max(eu[du >= d].max(), ev[dv >= d].max())) for d in DELTAS]


def target_error(n, corrupted):
    ut, vt = true_field(n)
    u, v = (corrupt(n, ut, vt)[:2] if corrupted else (ut, vt))
    _, _, tg = correct(n, u, v, "R")
    return max(float(np.abs(t - (ut if c == "u" else vt)[i_, js % n]).max()) for c, i_, js, t in tg)


def tools():
    ok = {}
    n = 64
    h = 1.0 / n
    ut, vt = true_field(n)
    d0 = float(np.abs(np.roll(ut, -1, 0) - ut + np.roll(vt, -1, 1) - vt).max() / h)
    ru, rv = density(n, 1e3)
    pu, pv = project_rho(ut, vt, ru, rv)
    d1 = float(max(np.abs(pu - ut).max(), np.abs(pv - vt).max()) / np.abs(ut).max())
    ok["T1"] = d0 <= 1e-10 and d1 <= 1e-9
    print("(T1) 正しい場の発散 %.1e、密度比 1e3 の射影での変化（相対）%.1e  %s" % (d0, d1, "当たり" if ok["T1"] else "外れ"))
    e = [target_error(m, False) for m in (128, 256)]
    o = float(np.log2(e[0] / e[1]))
    ok["T2"] = o >= 3.5
    print("(T2) 目標の誤差（誤差を足さない場）%.2e・%.2e、次数 %.2f  %s" % (e[0], e[1], o, "当たり" if ok["T2"] else "外れ"))
    e2 = target_error(128, True)
    ok["T3"] = abs(e2 - e[0]) <= 1e-12
    print("(T3) 誤差を足した場からの目標の誤差 %.6e（足さない場 %.6e）  %s" % (e2, e[0], "当たり" if ok["T3"] else "外れ"))
    fin = True
    uc, vc, _, _ = corrupt(n, ut, vt)
    for mode in ("none", "M0", "M1", "R"):
        for ratio in (1.0, 1e3):
            a, b, _ = correct(n, uc, vc, mode) if mode != "none" else (uc, vc, None)
            fin &= bool(np.isfinite(interior_error(n, a, b, ut, vt, ratio)).all())
    ok["T4"] = fin
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    ns = (64, 128, 256, 512)
    hit = {}
    table = {}
    for ratio in (1.0, 1e3):
        for mode, dfac in (("none", 0.0), ("M0", 0.0), ("M1", 0.0), ("R", 0.0), ("M1", 8.0)):
            vals = []
            for n in ns:
                ut, vt = true_field(n)
                uc, vc, _, _ = corrupt(n, ut, vt)
                a, b = (uc, vc) if mode == "none" else correct(n, uc, vc, mode, dxi=dfac / n**2)[:2]
                vals.append(interior_error(n, a, b, ut, vt, ratio))
            vals = np.array(vals)
            o = np.log2(vals[:-1] / vals[1:])
            table[(ratio, mode, dfac)] = o
            print("  密度比 %g、%s%s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                ratio, mode, "（界面の位置の誤差 8h²）" if dfac else "", "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    rng = lambda key, lo, hi: bool(((table[key] >= lo) & (table[key] <= hi)).all())      # noqa: E731
    hit["K1"] = all(rng((r, "none", 0.0), 1.7, 2.3) for r in (1.0, 1e3))
    hit["K2"] = all(rng((r, "M0", 0.0), 2.6, 3.4) for r in (1.0, 1e3))
    hit["K3"] = all(bool((table[(r, "M1", 0.0)] >= 3.4).all()) for r in (1.0, 1e3))
    hit["K4"] = all(bool((table[(r, "M1", 8.0)] >= 3.4).all()) for r in (1.0, 1e3))
    # (G) 密度の場の位置の誤差
    gv = []
    for n in (64, 128, 256, 512):
        h = 1.0 / n
        ut, vt = true_field(n)
        i = np.arange(n)
        X, Y = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
        phi = np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y) + 0.5 * np.sin(4 * np.pi * (X + Y))
        us, vs = ut + (phi - np.roll(phi, 1, 0)) / h, vt + (phi - np.roll(phi, 1, 1)) / h
        p0 = project_rho(us, vs, *density(n, 1e3))
        p1 = project_rho(us, vs, *density(n, 1e3, shift=8.0 * h * h))
        du, dv = dist_phys(n)
        gv.append([float(max(np.abs(p0[0] - p1[0])[du >= d].max(), np.abs(p0[1] - p1[1])[dv >= d].max())) for d in DELTAS])
    gv = np.array(gv)
    go = np.log2(gv[:-1] / gv[1:])
    hit["K5"] = bool(((go >= 1.5) & (go <= 2.5)).all())
    print("  (G) 密度の場の位置の誤差 8h²（密度比 1e3）：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
        "・".join("%.2e" % x for x in gv[:, 0]), "・".join("%.2f" % x for x in go[:, 0]), "・".join("%.2e" % x for x in gv[:, 1]), "・".join("%.2f" % x for x in go[:, 1])))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def second_tools():
    ok = {}
    n = 64
    ru, rv = density_geo(n, 1e3)
    tot = float((ru.sum() + rv.sum()) / (2 * n * n))
    exact = 1e-3 + (1.0 - 1e-3) * (XI[1] - XI[0])
    r1 = density_geo(n, 1.0)
    ok["T5"] = abs(tot - exact) <= 1e-12 and float(np.abs(r1[0] - 1.0).max()) <= 1e-12 and ru.min() >= 1e-3 - 1e-12 and ru.max() <= 1.0 + 1e-12
    print("(T5) 幾何の密度：平均 %.12f（厳密 %.12f）、密度比 1 で一様、範囲 [%.4g, %.4g]  %s" % (tot, exact, ru.min(), ru.max(), "当たり" if ok["T5"] else "外れ"))
    ut, vt = true_field(n)
    uc, vc, _, _ = corrupt(n, ut, vt)
    fin = all(np.isfinite(interior_error(n, *correct(n, uc, vc, m)[:2], ut, vt, 1e3)).all() for m in ("PM0", "PM1"))
    a, b, _ = correct(n, ut, vt, "PM0")
    same = float(max(np.abs(a - ut).max(), np.abs(b - vt).max()))
    ok["T6"] = bool(fin) and same <= 2.0 * target_error(n, False)
    print("(T6) PM0・PM1 の通し：有限 %s、誤差を足さない場に掛けた時の変化 %.2e（目標の誤差 %.2e の 2 倍以内）  %s" % (fin, same, target_error(n, False), "当たり" if ok["T6"] else "外れ"))
    print("道具の行（3 段目）：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def second():
    ns = (64, 128, 256, 512)
    hit = {}
    table = {}
    for ratio in (1.0, 1e3):
        for mode, dfac in (("none", 0.0), ("PM0", 0.0), ("PM1", 0.0), ("PM0", 8.0)):
            vals = []
            for n in ns:
                ut, vt = true_field(n)
                uc, vc, _, _ = corrupt(n, ut, vt)
                a, b = (uc, vc) if mode == "none" else correct(n, uc, vc, mode, dxi=dfac / n**2)[:2]
                vals.append(interior_error(n, a, b, ut, vt, ratio))
            vals = np.array(vals)
            o = np.log2(vals[:-1] / vals[1:])
            table[(ratio, mode, dfac)] = o[1:]
            print("  密度比 %g、%s%s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                ratio, mode, "（界面の位置の誤差 8h²）" if dfac else "", "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    hit["L1"] = all(bool(((table[(r, "none", 0.0)] >= 1.7) & (table[(r, "none", 0.0)] <= 2.3)).all()) for r in (1.0, 1e3))
    hit["L2"] = all(bool((table[(r, "PM0", 0.0)] >= 3.4).all()) for r in (1.0, 1e3))
    hit["L3"] = all(bool((table[(r, "PM0", 8.0)] >= 3.4).all()) for r in (1.0, 1e3))
    gv = []
    for n in ns:
        h = 1.0 / n
        ut, vt = true_field(n)
        i = np.arange(n)
        X, Y = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
        phi = np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y) + 0.5 * np.sin(4 * np.pi * (X + Y))
        us, vs = ut + (phi - np.roll(phi, 1, 0)) / h, vt + (phi - np.roll(phi, 1, 1)) / h
        p0 = project_rho(us, vs, *density_geo(n, 1e3))
        p1 = project_rho(us, vs, *density_geo(n, 1e3, shift=8.0 * h * h))
        du, dv = dist_phys(n)
        gv.append([float(max(np.abs(p0[0] - p1[0])[du >= d].max(), np.abs(p0[1] - p1[1])[dv >= d].max())) for d in DELTAS])
    gv = np.array(gv)
    go = np.log2(gv[:-1] / gv[1:])
    hit["L4"] = bool(((go[1:] >= 1.5) & (go[1:] <= 2.5)).all())
    print("  (G′) 幾何の密度、界面の位置のずれ 8h²（密度比 1e3）：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
        "・".join("%.2e" % x for x in gv[:, 0]), "・".join("%.2f" % x for x in go[:, 0]), "・".join("%.2e" % x for x in gv[:, 1]), "・".join("%.2f" % x for x in go[:, 1])))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def diag():
    """記録（見込み無し。3 段目の後に足した）：密度の作り（階段・幾何）と密度比での、PM1・R の内部の次数。R に界面の位置の誤差を入れた場合。"""
    def run(n, mode, ratio, dens, dfac=0.0):
        ut, vt = true_field(n)
        uc, vc, _, _ = corrupt(n, ut, vt)
        a, b = (uc, vc) if mode == "none" else correct(n, uc, vc, mode, dxi=dfac / n**2)[:2]
        pu, pv = project_rho(a, b, *dens(n, ratio))
        du, dv = dist_phys(n)
        return float(max(np.abs(pu - ut)[du >= DELTAS[0]].max(), np.abs(pv - vt)[dv >= DELTAS[0]].max()))
    for ratio in (10.0, 1e3):
        for dname, dens in (("階段", density), ("幾何", density_geo)):
            out = []
            for mode, dfac in (("none", 0.0), ("PM1", 0.0), ("R", 0.0), ("R", 8.0)):
                v = [run(n, mode, ratio, dens, dfac) for n in (128, 256)]
                out.append("%s%s %.2e・%.2e（%.2f）" % (mode, "+位置の誤差" if dfac else "", v[0], v[1], np.log2(v[0] / v[1])))
            print("  密度比 %g、%sの密度：" % (ratio, dname) + "  ".join(out), flush=True)


if __name__ == "__main__":
    if "--diag" in sys.argv:
        diag()
    elif "--tools" in sys.argv:
        tools()
    elif "--second-tools" in sys.argv:
        second_tools()
    elif "--second" in sys.argv:
        second()
    else:
        main()
