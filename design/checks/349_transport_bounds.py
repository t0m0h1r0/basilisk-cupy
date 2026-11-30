"""design/349 の確認：質量・運動量の輸送の有界性（小さい模型だけ。numpy。射影は含まない）。

記号   双対の制御体積 F の質量 m_F、運ばれる量 w_F（速度）。双対の面 e の質量の流束 𝓜_e ≥ 0（提供側 F → 受ける側 D）。
       更新  m'_F = m_F − Σ_出 𝓜 + Σ_入 𝓜、  m'_F w*_F = m_F w_F − Σ_出 𝓜_e ŵ_e + Σ_入 𝓜_e ŵ_e、  ŵ_e = w_提供側 + δ_e
       β_F = (m_F − Σ_出 𝓜)/(Σ_出 𝓜)      （提供側に残る質量 ÷ 出ていく質量）
制限（design/349 の 2 節。U は、面 e の向きに沿った提供側の上流の隣、D は受ける側）
  strict ：(w_D − w_F)(w_F − w_U) ≤ 0 なら δ = 0。そうでなければ、δ^H と同じ符号に限り、|δ| ≤ min(|δ^H|, |w_D − w_F|, β_F |w_F − w_U|)
  mass   ：|δ| ≤ min(|δ^H|, β_F max(|w_D − w_F|, |w_F − w_U|))      （符号の条件を付けない。質量の上限だけ）
  d2     ：319_mac_transport.py の small_mass と同じ切り替え（𝓜 (1 − C)/2 > θ (m − 𝓜) で δ = 0）
  none   ：δ = δ^H

予測と、読みの基準（実行の前に固定）
 A. 1 次元（重い相の帯の並進。VOF の流束は厳密。small_mass と同じ配置：N = 64、帯 16 セル、30 セル分の並進、初期値 sin + 1e-3 の乱れ）
    密度比 1・10・100・1e3・1e6、C = 0.1・0.25・0.5、帯の端の位置 0・0.3・0.5、形 cell（セル）・dual（算術の双対）・geo（幾何の双対）
  (A1) strict：全ての組で max|w| ÷ 初めの最大 ≤ 1 + 1e-12（証明からの帰結。外れたら、証明か模型の誤り）。
  (A2) mass ：全ての組で ≤ 1.05、かつ、同じ C・位置・形での密度比 1 の値との差が 0.02 以下（密度比に依らない）。
  (A3) none ：密度比 100 以上で 1e3 を超える組がある（既知の (T6) の再現）。d2 の θ = 1 は 1.01 以下だが 1 を超える組がある、θ = 3 は 2 を超える組がある（既知）。
  (A4) geo（幾何の質量、1 次元では中央の面の流束が厳密に求まる）：donor と strict で ≤ 1 + 1e-12。
 B. 1 次元の精度（滑らかな w = sin 2πx、帯 [0.2, 0.6]、並進 0.37、C = 0.4、N = 64〜512。厳密解は並進）
  (B1) donor：L1 の次数 0.8〜1.1（密度比 1・1e3、形 dual・geo）。
  (B2) mass ：L1 の次数 ≥ 1.8（密度比 1・1e3）。密度比 1 では最大の誤差の次数も ≥ 1.8。密度比 1e3 の最大の誤差の次数は予測しない（界面の隣で局所的に 1 次の見込み：記録）。
  (B3) strict：L1 の次数 ≥ 1.5（極値での切り落としがある。最大の誤差の次数は予測しない）。
  (B4) dual と geo の L1 の誤差の比（N = 256、密度比 1e3、同じ制限）は 0.5〜2 の間（滑らかな w では、質量の取り方で精度は変わらない、という見込み）。
 C. 2 次元の代数の確認（周期の格子の制御体積。質量は 1 と 1/密度比 と中間の乱数、面の流束は乱数で、制御体積ごとに Σ_出 = γ m、γ ∈ (0, 1)
    （3 分の 1 は 1 − 10^(−6〜0)：ほぼ全部が出ていく）。w は乱数。δ^H は中心の値（(w_D − w_F)/2）。200 通り）
  (C1) strict：w* は、F と、面で隣り合う 4 つの値の最小と最大の間（外れ ≤ 1e-12）。密度比 1・1e3・1e6。
  (C2) mass ：|w* − w_F| ≤ F の周りの最大の差（外れ ≤ 1e-12）。密度比に依らない。
  (C3) none ：max|w* − w_F| ÷ 周りの最大の差 が、密度比 1e3 で 10 以上、1e6 でさらに 10 倍以上。
 D. 段を分けた輸送（幾何の質量。design/349 の 3 節）
  (D1) 監修の反例（design/319 の M.4 節）：1 段では 250、2 段（輸送 → 再配分）では 0.996。
  (D2) 乱数の輪（16 個、1 万通り、密度比 1e3・1e6）：2 段（どちらも提供側の値、段ごとに Σ_出 ≤ その時点の質量）は max|w*| ÷ max|w| ≤ 1 + 1e-12。
       1 段（流束の和を、古い値の提供側で一度に当てる）は、1 を超える場合があり、最大は密度比 1e3 で 10 以上。

第 2 版で追加（監修の判定、対象 14c79ba の重要 1：方向ごとの掃過と、膨張の補正。予測は、実行の前のコミットに固定）
 S. 掃過の形：m' = m − Σ_出 + Σ_入 + K（K は膨張の補正の質量）、運動量には K × w を足す。
    前提 (O′)：m − Σ_出 + min(K, 0) ≥ 0。  β′_F = (m_F − Σ_出 + min(K_F, 0))/Σ_出
  (S1) 監修の反例（m = 1、流出 0.5、流入 0.9、K = −0.4、w_F = 1、w_U = 0、w_D = 2、流入の値 0）：β では w* = −0.40、β′ では 0.00。
  (S2) 2 次元の代数の確認（C と同じ作り。K は乱数で、(O′) を満たす範囲。運動量の補正は K × w_F。1 − γ ≥ 1e-3、200 通り、密度比 1e3）：
       β′ の strict は、F と隣の値の最小と最大の間（外れ ≤ 1e-11）。β のままの strict は、外れが 0.01 を超える場合がある。
  (S3) 2 回の掃過（1 つの制御体積、提供側の値、K² = −K¹。乱数 2 万通り、掃過ごとに (O′) を満たす）
       「その時点の値」の形（K × その掃過の始めの w_F）：常に凸結合（外れ ≤ 1e-12）。ただし 2 回の補正の和 K¹ (w⁰_F − w¹_F) は 0 でない（保存が破れる）。
       「始めの値」の形（K × ステップの始めの w⁰_F：補正の和は 0 で、保存する）：w⁰_F の係数は W = m⁰ − Σ_出¹ − Σ_出² (m⁰ − Σ_出¹ + K¹)/m¹ に等しい（差 ≤ 1e-12）。
       W ≥ 0 の場合は凸結合（外れ ≤ 1e-12）。W < 0 の場合があり（K¹ > 0 のときだけ）、そのとき外れが 0.01 を超える場合がある。

実行：python design/checks/349_transport_bounds.py        （約 1 分）
      python design/checks/349_transport_bounds.py --post （結果の後に追加した切り分け。予測は無い）
      python design/checks/349_transport_bounds.py --sweep（第 2 版の S）
"""

import itertools

import numpy as np


def _ov(lo, hi, a, b):
    return np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None)


def mass_in(lo, hi, a, b, rho1, rho2):
    """Mass in [lo, hi] (arrays), the heavy phase in [a, b) repeated with period 1."""
    ov = sum(_ov(lo, hi, a + s, b + s) for s in (-2.0, -1.0, 0.0, 1.0, 2.0))
    return rho2 * (hi - lo) + (rho1 - rho2) * ov


def limit(dh, w, beta, out, mm, C, kind, theta):
    """The limited correction δ for a flow to the right (U = F − 1, D = F + 1)."""
    du, dd = w - np.roll(w, 1), np.roll(w, -1) - w
    if kind == "donor":
        return np.zeros_like(w), 0
    if kind == "none":
        return dh, 0
    if kind == "d2":
        return np.where(out * (1 - C) / 2 > theta * np.maximum(mm - out, 0.0), 0.0, dh), 0
    if kind == "mass":
        cap = beta * np.maximum(np.abs(du), np.abs(dd))
        return np.sign(dh) * np.minimum(np.abs(dh), cap), int((cap < np.abs(dh)).sum())
    if kind == "mass_du":                                                     # 結果の後に追加：上限は上流の差だけ（符号の条件なし）
        return np.sign(dh) * np.minimum(np.abs(dh), beta * np.abs(du)), 0
    if kind == "strict":
        ok = (du * dd > 0) & (dh * dd > 0)
        cap = np.minimum(np.abs(dd), beta * np.abs(du))
        d = np.where(ok, np.sign(dd) * np.minimum(np.abs(dh), cap), 0.0)
        return d, int((ok & (beta * np.abs(du) < np.minimum(np.abs(dh), np.abs(dd)))).sum())
    raise ValueError(kind)


def run1d(n, ratio, C, form, kind, steps, a0, b0, w0, theta=None):
    """Returns (peak / start, w, the centres of the control volumes, the travel, the number of faces where the mass cap was active)."""
    h = 1.0 / n
    rho1, rho2 = 1.0, 1.0 / ratio
    xf = np.arange(n + 1) * h
    xc = xf[:-1] + 0.5 * h
    a, b = a0, b0
    x = xc if form == "cell" else xf[1:]
    w = w0(x)
    start = peak = np.abs(w).max()
    active = 0
    for _ in range(steps):
        if form == "geo":
            mm = mass_in(xc, xc + h, a, b, rho1, rho2)                       # [x_i, x_{i+1}] between the cell centres
            out = mass_in(xc + h - C * h, xc + h, a, b, rho1, rho2)          # swept through the centre of cell i + 1
            mm1 = mass_in(xc, xc + h, a + C * h, b + C * h, rho1, rho2)
        else:
            m = mass_in(xf[:-1], xf[1:], a, b, rho1, rho2)
            Mr = mass_in(xf[1:] - C * h, xf[1:], a, b, rho1, rho2)
            m1 = mass_in(xf[:-1], xf[1:], a + C * h, b + C * h, rho1, rho2)
            if form == "cell":
                mm, mm1, out = m, m1, Mr
            else:
                mm, mm1 = 0.5 * (m + np.roll(m, -1)), 0.5 * (m1 + np.roll(m1, -1))
                out = 0.5 * (Mr + np.roll(Mr, -1))
        assert np.abs(mm1 - (mm - out + np.roll(out, 1))).max() < 1e-12 * h
        assert (mm - out).min() > -1e-14 * h
        beta = np.maximum(mm - out, 0.0) / out
        dh = 0.25 * (1 - C) * (np.roll(w, -1) - np.roll(w, 1))
        d, na = limit(dh, w, beta, out, mm, C, kind, theta)
        active += na
        wh = w + d
        w = (mm * w - out * wh + np.roll(out * wh, 1)) / mm1
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        peak = max(peak, np.abs(w).max())
    return peak / start, w, x, steps * C * h, active


def part_a():
    print("A. 1 次元の有界性：max|w| ÷ 初めの最大（C = 0.1・0.25・0.5、位置 0・0.3・0.5 の 9 通りの最大）")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    kinds = [("donor", None), ("strict", None), ("mass", None), ("d2", 1.0), ("d2", 3.0), ("none", None)]
    print("  形    密度比   " + "  ".join("%-10s" % (k if t is None else "d2 θ=%g" % t) for k, t in kinds) + "  mass：密度比 1 との差の最大")
    for form in ("cell", "dual", "geo"):
        base = {}
        for ratio in (1.0, 10.0, 100.0, 1e3, 1e6):
            row, dev = [], 0.0
            for kind, theta in kinds:
                worst = 0.0
                for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
                    shift = 0.0 if form == "cell" else 0.5 * h
                    w0 = lambda x, s=shift: np.sin(2 * np.pi * (x if s == 0.0 else x - 0.5 * h + s)) + noise   # noqa: E731
                    with np.errstate(over="ignore", invalid="ignore"):
                        g = run1d(n, ratio, C, form, kind, int(30 / C), (8 + off) * h, (24 + off) * h, w0, theta)[0]
                    g = g if np.isfinite(g) else np.inf
                    worst = max(worst, g)
                    if kind == "mass":
                        if ratio == 1.0:
                            base[(C, off)] = g
                        dev = max(dev, abs(g - base[(C, off)]))
                row.append(worst)
            print("  %-5s %-7g  " % (form, ratio) + "  ".join("%-10.6g" % v for v in row) + "  %.2e" % dev)


def part_b():
    print("B. 1 次元の精度（滑らかな w、帯 [0.2, 0.6]、並進 0.37、C = 0.4）：L1 / 最大の誤差と、次数（隣の N との比から）")
    C = 0.4
    w0 = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    keep = {}
    for ratio in (1.0, 1e3):
        for form in ("dual", "geo"):
            for kind in ("donor", "strict", "mass"):
                errs = []
                for n in (64, 128, 256, 512):
                    _, w, x, travel, active = run1d(n, ratio, C, form, kind, int(0.37 * n / C), 0.2, 0.6, w0)
                    e = np.abs(w - w0(x - travel))
                    errs.append((e.mean(), e.max(), active))
                    keep[(ratio, form, kind, n)] = e.mean()
                o1 = [np.log2(errs[i][0] / errs[i + 1][0]) for i in range(3)]
                oi = [np.log2(errs[i][1] / errs[i + 1][1]) for i in range(3)]
                print("  密度比 %-5g %-4s %-6s L1 %s 次数 %s | 最大 %s 次数 %s | 質量の上限が効いた面（延べ）%s" % (
                    ratio, form, kind, " ".join("%.2e" % v[0] for v in errs), " ".join("%.2f" % v for v in o1),
                    " ".join("%.2e" % v[1] for v in errs), " ".join("%.2f" % v for v in oi), " ".join("%d" % v[2] for v in errs)))
    for kind in ("donor", "strict", "mass"):
        print("  (B4) L1 の誤差の比 dual ÷ geo（N = 256、密度比 1e3、%s）：%.3f" % (kind, keep[(1e3, "dual", kind, 256)] / keep[(1e3, "geo", kind, 256)]))


def led2d(nx, ny, ratio, rng, gamma_exp=6):
    """One random case on a periodic grid of control volumes. Returns the violations of (C1), (C2) and the growth of 'none'."""
    f = rng.choice([0.0, 1.0, -1.0], size=(nx, ny))
    f = np.where(f < 0, rng.random((nx, ny)), f)
    m = 1.0 / ratio + (1.0 - 1.0 / ratio) * f
    w = rng.standard_normal((nx, ny))
    # fluxes: Fx[i, j] from (i, j) to (i + 1, j) if positive; Fy likewise
    Fx = rng.standard_normal((nx, ny)) * rng.choice([1.0, 1.0 / ratio], size=(nx, ny))
    Fy = rng.standard_normal((nx, ny)) * rng.choice([1.0, 1.0 / ratio], size=(nx, ny))

    def outsum(Fx, Fy):
        return np.maximum(Fx, 0) + np.maximum(-np.roll(Fx, 1, 0), 0) + np.maximum(Fy, 0) + np.maximum(-np.roll(Fy, 1, 1), 0)
    gam = rng.random((nx, ny))
    gam = np.where(rng.random((nx, ny)) < 1 / 3, 1.0 - 10.0 ** (-gamma_exp * rng.random((nx, ny))), gam)
    scale = gam * m / np.maximum(outsum(Fx, Fy), 1e-300)
    Fx = np.where(Fx > 0, Fx * scale, Fx * np.roll(scale, -1, 0))             # each flux is scaled by its donor
    Fy = np.where(Fy > 0, Fy * scale, Fy * np.roll(scale, -1, 1))
    out = outsum(Fx, Fy)
    beta = np.maximum(m - out, 0.0) / np.maximum(out, 1e-300)
    res = {}
    for kind in ("strict", "mass", "none"):
        dp = np.zeros((nx, ny))                                               # the change of m w
        for ax, F in ((0, Fx), (1, Fy)):
            wp = np.roll(w, -1, ax)                                           # the value on the + side of the face
            for sgn in (1, -1):                                               # sgn = 1: the donor is the − side
                Fm = np.maximum(sgn * F, 0.0)
                if sgn == 1:
                    wF, wD, wU, bF = w, wp, np.roll(w, 1, ax), beta
                else:
                    wF, wD, wU, bF = wp, w, np.roll(w, -2, ax), np.roll(beta, -1, ax)
                du, dd = wF - wU, wD - wF
                dh = 0.5 * dd
                if kind == "none":
                    d = dh
                elif kind == "mass":
                    d = np.sign(dh) * np.minimum(np.abs(dh), bF * np.maximum(np.abs(du), np.abs(dd)))
                else:
                    d = np.where(du * dd > 0, np.sign(dd) * np.minimum(np.abs(dh), np.minimum(np.abs(dd), bF * np.abs(du))), 0.0)
                flux = Fm * (wF + d)                                          # leaves the donor, enters the receiver
                if sgn == 1:
                    dp += -flux + np.roll(flux, 1, ax)
                else:
                    dp += -np.roll(flux, 1, ax) + flux
        m1 = m - out + (np.maximum(np.roll(Fx, 1, 0), 0) + np.maximum(-Fx, 0) + np.maximum(np.roll(Fy, 1, 1), 0) + np.maximum(-Fy, 0))
        ws = (m * w + dp) / m1
        nb = np.stack([w, np.roll(w, 1, 0), np.roll(w, -1, 0), np.roll(w, 1, 1), np.roll(w, -1, 1)])
        loc = np.abs(nb - w).max(axis=0)
        if kind == "strict":
            res["C1"] = max((ws - nb.max(axis=0)).max(), (nb.min(axis=0) - ws).max(), 0.0)
        elif kind == "mass":
            res["C2"] = max((np.abs(ws - w) - loc).max(), 0.0)
        else:
            res["C3"] = (np.abs(ws - w) / loc).max()
    return res


def part_c():
    print("C. 2 次元の代数の確認（12 × 10 の周期の格子、200 通りの最大）")
    for ratio in (1.0, 1e3, 1e6):
        rng = np.random.default_rng(1)
        rs = [led2d(12, 10, ratio, rng) for _ in range(200)]
        print("  密度比 %-6g (C1) strict の外れ %.1e   (C2) mass の外れ %.1e   (C3) none の増幅 %.3e" % (
            ratio, max(r["C1"] for r in rs), max(r["C2"] for r in rs), max(r["C3"] for r in rs)))


def staged_ring(k, ratio, rng):
    f = rng.choice([0.0, 1.0, -1.0], size=k)
    f = np.where(f < 0, rng.random(k), f)
    m = 1.0 / ratio + (1.0 - 1.0 / ratio) * f
    w = rng.standard_normal(k)

    def fluxes(mass):
        F = rng.standard_normal(k) * rng.choice([1.0, 1.0 / ratio], size=k)   # F[i]: from i to i + 1 if positive
        out = np.maximum(F, 0) + np.maximum(-np.roll(F, 1), 0)
        sc = rng.random(k) * mass / np.maximum(out, 1e-300)
        return np.where(F > 0, F * sc, F * np.roll(sc, -1))

    def donor_step(mass, val, F):
        wd = np.where(F > 0, val, np.roll(val, -1))                           # the donor's value on each edge
        m1 = mass - F + np.roll(F, 1)
        return m1, (mass * val - F * wd + np.roll(F * wd, 1)) / m1
    F1 = fluxes(m)
    m_mid, w_mid = donor_step(m, w, F1)
    F2 = fluxes(m_mid)
    m_new, w_two = donor_step(m_mid, w_mid, F2)
    m_chk, w_one = donor_step(m, w, F1 + F2)
    assert np.abs(m_chk - m_new).max() < 1e-12 * max(1.0, np.abs(m_new).max())
    s = np.abs(w).max()
    return np.abs(w_two).max() / s, np.abs(w_one).max() / s


def part_d():
    print("D. 段を分けた輸送")
    # the auditor's counterexample (design/319, M.4): A light (m = 1, w = 0); 250 of heavy fluid (w = 1) enters A, 250 leaves A to B
    mA, wA, inflow, win, redis = 1.0, 0.0, 250.0, 1.0, 250.0
    one = (mA * wA + inflow * win - redis * wA) / (mA + inflow - redis)
    w_mid = (mA * wA + inflow * win) / (mA + inflow)
    two = ((mA + inflow) * w_mid - redis * w_mid) / (mA + inflow - redis)
    print("  (D1) 監修の反例：1 段 %.3f、2 段 %.3f" % (one, two))
    for ratio in (1e3, 1e6):
        rng = np.random.default_rng(2)
        rs = np.array([staged_ring(16, ratio, rng) for _ in range(10000)])
        print("  (D2) 密度比 %-6g 2 段の最大 %.12f   1 段の最大 %.3e（1 + 1e-9 を超えた割合 %.3f）" % (
            ratio, rs[:, 0].max(), rs[:, 1].max(), (rs[:, 1] > 1 + 1e-9).mean()))


def sweep2d(nx, ny, ratio, rng):
    """One sweep with a dilation term K on a periodic grid (fluxes in both directions are kept: the algebra is the same)."""
    f = rng.choice([0.0, 1.0, -1.0], size=(nx, ny))
    f = np.where(f < 0, rng.random((nx, ny)), f)
    m = 1.0 / ratio + (1.0 - 1.0 / ratio) * f
    w = rng.standard_normal((nx, ny))
    Fx = rng.standard_normal((nx, ny)) * rng.choice([1.0, 1.0 / ratio], size=(nx, ny))
    Fy = rng.standard_normal((nx, ny)) * rng.choice([1.0, 1.0 / ratio], size=(nx, ny))

    def outsum(Fx, Fy):
        return np.maximum(Fx, 0) + np.maximum(-np.roll(Fx, 1, 0), 0) + np.maximum(Fy, 0) + np.maximum(-np.roll(Fy, 1, 1), 0)
    gam = rng.random((nx, ny))
    gam = np.where(rng.random((nx, ny)) < 1 / 3, 1.0 - 10.0 ** (-3 * rng.random((nx, ny))), gam)
    scale = gam * m / np.maximum(outsum(Fx, Fy), 1e-300)
    Fx = np.where(Fx > 0, Fx * scale, Fx * np.roll(scale, -1, 0))
    Fy = np.where(Fy > 0, Fy * scale, Fy * np.roll(scale, -1, 1))
    out = outsum(Fx, Fy)
    K = np.where(rng.random((nx, ny)) < 0.5, -rng.random((nx, ny)) * (m - out) * (1 - 1e-3), rng.random((nx, ny)) * 0.5 * m)
    inn = np.maximum(np.roll(Fx, 1, 0), 0) + np.maximum(-Fx, 0) + np.maximum(np.roll(Fy, 1, 1), 0) + np.maximum(-Fy, 0)
    m1 = m - out + inn + K
    res = {}
    for name, beta in (("beta", np.maximum(m - out, 0.0) / np.maximum(out, 1e-300)),
                       ("beta'", np.maximum(m - out + np.minimum(K, 0.0), 0.0) / np.maximum(out, 1e-300))):
        dp = K * w
        for ax, F in ((0, Fx), (1, Fy)):
            wp = np.roll(w, -1, ax)
            for sgn in (1, -1):
                Fm = np.maximum(sgn * F, 0.0)
                if sgn == 1:
                    wF, wD, wU, bF = w, wp, np.roll(w, 1, ax), beta
                else:
                    wF, wD, wU, bF = wp, w, np.roll(w, -2, ax), np.roll(beta, -1, ax)
                du, dd = wF - wU, wD - wF
                d = np.where(du * dd > 0, np.sign(dd) * np.minimum(np.abs(0.5 * dd), np.minimum(np.abs(dd), bF * np.abs(du))), 0.0)
                flux = Fm * (wF + d)
                dp += (-flux + np.roll(flux, 1, ax)) if sgn == 1 else (-np.roll(flux, 1, ax) + flux)
        ws = (m * w + dp) / m1
        nb = np.stack([w, np.roll(w, 1, 0), np.roll(w, -1, 0), np.roll(w, 1, 1), np.roll(w, -1, 1)])
        res[name] = max((ws - nb.max(axis=0)).max(), (nb.min(axis=0) - ws).max(), 0.0)
    return res


def two_sweeps(rng, ratio):
    """One control volume, two sweeps with K2 = −K1, donor values. Returns the violations and the weight identity."""
    m0 = rng.choice([1.0, 1.0 / ratio, 1.0 / ratio + rng.random()])
    w0, a, b = rng.random(3)                                                  # w_F, the x-inflow value, the y-inflow value
    K1 = (rng.random() - 0.5) * m0
    out1 = rng.random() * (m0 + min(K1, 0.0))
    in1 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m1 = m0 - out1 + in1 + K1
    K2 = -K1
    if m1 + min(K2, 0.0) <= 0:
        return None
    out2 = rng.random() * (m1 + min(K2, 0.0))
    in2 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m2 = m1 - out2 + in2 + K2
    if m1 <= 1e-9 or m2 <= 1e-9:
        return None
    p1 = m0 * w0 - out1 * w0 + in1 * a + K1 * w0
    w1 = p1 / m1
    w_cur = (p1 - out2 * w1 + in2 * b + K2 * w1) / m2
    w_sta = (p1 - out2 * w1 + in2 * b + K2 * w0) / m2
    lo, hi = min(w0, a, b), max(w0, a, b)
    viol = lambda v: max(v - hi, lo - v, 0.0)                                 # noqa: E731
    W = m0 - out1 - out2 * (m0 - out1 + K1) / m1
    coef = (m1 - out2) * (m0 - out1 + K1) / m1 + K2                           # the weight of w0 in m2 w_sta
    return viol(w_cur), viol(w_sta), W, abs(coef - W), K1, abs(K1 * (w0 - w1))


def part_s():
    print("S. 掃過の形（膨張の補正つき）")
    m, out, inn, K, wF, wU, wD, win = 1.0, 0.5, 0.9, -0.4, 1.0, 0.0, 2.0, 0.0
    for name, beta in (("β", (m - out) / out), ("β′", (m - out + min(K, 0.0)) / out)):
        d = min(abs(0.5 * (wD - wF)) * 2, abs(wD - wF), beta * abs(wF - wU))  # the cap itself (the counterexample uses δ at the cap)
        print("  (S1) %s = %.2f：w* = %.2f" % (name, beta, (m * wF - out * (wF + d) + inn * win + K * wF) / (m - out + inn + K)))
    rng = np.random.default_rng(3)
    rs = [sweep2d(12, 10, 1e3, rng) for _ in range(200)]
    print("  (S2) strict の外れの最大：β′ %.1e   β のまま %.3e" % (max(r["beta'"] for r in rs), max(r["beta"] for r in rs)))
    rng = np.random.default_rng(4)
    rows = [r for r in (two_sweeps(rng, 1e3) for _ in range(20000)) if r is not None]
    R = np.array(rows)
    neg = R[:, 2] < 0
    print("  (S3) 有効な %d 通り。「その時点の値」の外れの最大 %.1e、補正の和 |K¹ (w⁰ − w¹)| の最大 %.3f" % (len(R), R[:, 0].max(), R[:, 5].max()))
    print("       「始めの値」：係数と W の差の最大 %.1e。W ≥ 0 の外れの最大 %.1e。W < 0 は %d 通り（うち K¹ > 0 が %d）、その外れの最大 %.3f" % (
        R[:, 3].max(), R[~neg, 1].max(), neg.sum(), (neg & (R[:, 4] > 0)).sum(), R[neg, 1].max() if neg.any() else 0.0))


def post():
    """結果の後に追加（予測は無い。外れの原因の切り分けと、記録のための値）。"""
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    print("E1. A の strict・donor の、1 からの超過の最大（全ての形・密度比・C・位置）")
    for kind in ("donor", "strict"):
        worst = -np.inf
        for form, ratio, C, off in itertools.product(("cell", "dual", "geo"), (1.0, 10.0, 100.0, 1e3, 1e6), (0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            w0 = lambda x: np.sin(2 * np.pi * x) + noise                       # noqa: E731
            worst = max(worst, run1d(n, ratio, C, form, kind, int(30 / C), (8 + off) * h, (24 + off) * h, w0)[0] - 1.0)
        print("  %-6s %.2e" % (kind, worst))
    print("E2. mass が増える場所（cell、密度比 1e3、C = 0.25、位置 0.3）：最大の |w| の場所と、帯の後ろの端・前の端（セルの単位）")
    a, b, C = (8.3) * h, (24.3) * h, 0.25
    w0 = lambda x: np.sin(2 * np.pi * x) + noise                               # noqa: E731
    for steps in (4, 8, 16, 32, 64, 120):
        g, w, x, tr, _ = run1d(n, 1e3, C, "cell", "mass", steps, a, b, w0)
        i = np.abs(w).argmax()
        print("  %3d ステップ  max|w| ÷ 初め %-8.3f（その時点の最大 %.3f）場所 %.1f  後ろの端 %.2f  前の端 %.2f" % (
            steps, g, np.abs(w).max() / np.abs(w0(x)).max(), x[i] / h, (a + tr) / h, (b + tr) / h))
    print("E3. donor の、界面の重い相の側の層（dual、密度比 1e3、N = 256、帯 [0.2, 0.6]）：最大の誤差と、2 |w'| √(D t/π)、D t = h (1 − C)/2 × 並進")
    wsm = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    slope = 2 * np.pi * abs(np.cos(2 * np.pi * 0.6))
    for tr, C in itertools.product((0.05, 0.1, 0.2, 0.4, 0.8), (0.1, 0.4)):
        _, w, x, t2, _ = run1d(256, 1e3, C, "dual", "donor", int(tr * 256 / C), 0.2, 0.6, wsm)
        e = np.abs(w - wsm(x - t2)).max()
        est = 2 * slope * np.sqrt((1 - C) / 2 / 256 * t2 / np.pi)
        print("  並進 %.2f C %.1f  最大の誤差 %.3e  式 %.3e  比 %.2f" % (tr, C, e, est, e / est))
    print("E4. 2 次元の (C1) の外れは、丸めか：γ の上限を変える（密度比 1e6、200 通り）")
    for expo in (6, 3, 1):
        rng = np.random.default_rng(1)
        print("  1 − γ ≥ 1e-%d ： 外れ %.1e" % (expo, max(led2d(12, 10, 1e6, rng, expo)["C1"] for _ in range(200))))
    print("E6. 上限を上流の差だけにした形（mass_du。結果の後の確認で、予測は無い）：A と同じ 9 通りの最大（密度比 1・10・100・1e3・1e6）")
    for form in ("cell", "dual", "geo"):
        row = []
        for ratio in (1.0, 10.0, 100.0, 1e3, 1e6):
            w0 = lambda x: np.sin(2 * np.pi * x) + noise                       # noqa: E731
            row.append(max(run1d(n, ratio, C, form, "mass_du", int(30 / C), (8 + off) * h, (24 + off) * h, w0)[0]
                           for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5))))
        print("  %-5s %s" % (form, " ".join("%.5f" % v for v in row)))
    print("E5. 既にある切り替え（d2）の精度（B と同じ配置、dual、密度比 1e3）：L1 と最大の誤差")
    for theta in (1.0, 3.0):
        errs = []
        for nn in (64, 128, 256, 512):
            with np.errstate(over="ignore", invalid="ignore"):
                _, w, x, t2, _ = run1d(nn, 1e3, 0.4, "dual", "d2", int(0.37 * nn / 0.4), 0.2, 0.6, wsm, theta)
            e = np.abs(w - wsm(x - t2))
            errs.append((e.mean(), e.max()))
        print("  θ = %g  L1 %s | 最大 %s" % (theta, " ".join("%.2e" % v[0] for v in errs), " ".join("%.2e" % v[1] for v in errs)))


if __name__ == "__main__":
    import sys
    if "--post" in sys.argv:
        post()
        sys.exit(0)
    if "--sweep" in sys.argv:
        part_s()
        sys.exit(0)
    part_a()
    part_b()
    part_c()
    part_d()
    print("ok（予測との照合は design/349）")
