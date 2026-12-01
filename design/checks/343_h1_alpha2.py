"""design/343 の H1 の 3 本目（α2：F の判断、PR #437）。候補 (i)（K-C）に、α の答え（位置の扱い）を入れた形を、1 本目と同じ模型の行に当てる。
1 次元の模型だけ（numpy。ソルバーは動かさない。**候補は足さない：候補 (i) の式を直すだけ**）。
**予測と読みは、流す前に、このコミットに固定して push する。**

形（提供側 G、上流の隣 U、受け取る側 D。a = w_D − w_G、b = w_G − w_U。ω_a・ω_b・g・β は K-C のまま：design/343_h1_density_jump_operators.md の 4.1 節）
  x*_X：制御体積 X の質量の重心。x_S：面の掃過の区間の質量の重心（算術の双対では、2 つのセルの面の区間を合わせた質量の重心）
  **K-Cp：δ = min(1, β_G) × (x_S − x*_G) × [ω_a a/(x*_D − x*_G) + ω_b b/(x*_G − x*_U)]**
  （一様な密度では x_S − x*_G = ½(1 − C) h、間隔は h で、K-C と同じ。重みの和 ω_a + ω_b は、どちらかの隣が G より軽くなければ 1）
  片方ずつの対照（監修の案。F の指示）：K-Cp-状態（状態の位置だけを質量の重心に。評価は幾何の中心）、K-Cp-評価（評価の位置だけ）、K-C（どちらも無し）
  同じ 4 通りを、α の 2 点の式（S3：δ = (x_S − x*_G) b/(x*_G − x*_U)。重み無し）にも当てる：S3・S3-状態・S3-評価・S3g
質量と位置は、区分的に一定の密度の厳密な積分（∫ρ、∫ρx）。初めの値と参照は、質量で重みづけた平均（1 本目・α と同じ）。

行と予測（強さつき）
  (C0) 道具の確かめ：位置を考えない形が、1 本目の K-C（`343_h1_models.step`）と一致（1e-12）。S3・S3g の界面の近くの局所の誤差（N = 1024、6 条件）が、
       α の記録（`343_h1_alpha.py --post3`）と相対 1 % で一致
  (E7) 監修の片方ずつの対照の再現：S3-状態・S3-評価の、界面の近くの max|e¹| ÷ (C h)（幾何の双対、N = 1024、6 条件）が、監修の値
       （PR #437：状態だけ 0.645・0.586・1.35・0.84・366・571、評価だけ 1.91・1.74・4.43・5.66・4430・5670）と相対 10 % で一致（中：作りが同じなら）
  (E6) K-Cp の 1 ステップの局所の誤差（幾何の双対、α の 4 回目と同じ 6 条件）：界面の近くの p ≥ 0.8、かつ N = 1024 の大きさが K-C の 0.1 倍以下
       （**弱い**：min(1, β) の重みが、位置の補正を削る制御体積で、0 次が残りうる。両方の隣が軽い所では、提供側の値に落ちる）
  (E1) 一様な w：K-Cp のずれ ≤ 10 r ε（算術の双対。1 本目と同じ 9 通り × 密度比 3 つ）
  (E2) **K-Cp の行列のノルム（算術の双対、N = 64、C = 0.25、256 ステップの間の最大、位置 0・0.3 h）：密度比 1e3・1e6 の値が、密度比 1 の値の
       2 倍以内、かつ 1e6 の値が 1e3 の値の 2 倍以内**（弱い：係数は、位置の比で最大 2 倍の程度に増えるだけ、という見積もり）
  (E3) K-Cp の最大値の増え方：密度比 1 の値の 1.05 倍以内（弱い）
  (E4) 滑らかな場（算術の双対、帯 [0.2, 0.6]、並進 0.37、C = 0.4、N = 64〜1024）：K-Cp の最大の誤差の次数（512 → 1024）は、密度比 1e3・1e6 とも
       **0.9〜1.6**（弱い〜中：運ぶ値が 2 次なら、界面の近くの 1 ステップの誤差は 1 次で、足し合わされれば全体も 1 次の程度）。L1 の次数 ≥ 1.7。
       最大の誤差（N = 512、密度比 1e3）は、K-C の 0.5 倍以下
  (E5) 記録：折れのある場の次数、片方ずつの対照（K-Cp-状態・K-Cp-評価）の (E2)・(E4) の値、幾何の双対での (E2)
読み（#343 の打ち切りの条件と、F の止める条件への当て方。流す前に固定。上から順）
  A  (E2) が外れ、または、(E4) の誤差が非有限か、格子を細かくすると増える（次数 < 0）
       → 「位置の扱いを入れた K-C は、質量のノルムで増える（または不安定）：候補 (i) は不成立。ここで止める」
  B  (E2) が当たり、(E4) の最大の誤差の次数が、密度比 1e3・1e6 とも 1.8 以上 → 「候補 (i) は、1 次元の模型で、打ち切りの条件の両方を満たす」
  C  (E2) が当たり、次数が 1.8 未満 → 「有界だが、界面の近くは 2 次に届かない（次数を書く）：候補 (i) は、打ち切りの条件の後ろを満たさない」
限界   1 次元、1 回の掃過、格子にそろう界面、一様な並進、受動的な量、線形の形。2 次元・斜め・運動量・射影つきでは、見ていない。

結果（予測のコミット edf8c5e の後）：当たり 6（(C0)・(E7)・(E6)・(E1)・(E3)・(E2)）、外れ 1（(E4)）。固定した読みは **C**
  (C0) 差 7.1e-15、α の記録との差 2.7e-4。(E7) 監修の値との差 0.4 % 以内
  (E6) K-Cp の界面の近くの局所の誤差（N = 512 → 1024）：0.026 → 0.013、0.016 → 0.0079、0.047 → 0.024、0.028 → 0.014、0.048 → 0.024、0.029 → 0.014
       （6 条件とも p = 1.00〜1.01。K-C は 1.5〜3.0）
  (E1) ずれ 0。(E3) 最大値の増え方 1.000（密度比 1e3・1e6）
  (E2) **K-Cp の行列のノルム：1.153・1.155（位置 0）、1.022・1.022（0.3 h）。幾何の双対では 1.0009・1.002**（K-C：1.015・1.012）
  **(E4) 外れ**：K-Cp の最大の誤差の次数 0.88・0.88（予測 0.9〜1.6）。L1 は 1.70・1.70（予測の内）。最大の誤差は K-C の 0.42 倍（N = 512）・0.39 倍（N = 1024）
       滑らかな場・密度比 1e3 の最大の誤差（N = 64〜1024）：K-Cp 4.99e-2・2.49e-2・1.25e-2・6.78e-3・3.68e-3、K-C 7.73e-2・4.46e-2・2.68e-2・1.61e-2・9.53e-3
  (E5) 折れのある場：K-Cp 最大 0.89、L1 1.61（K-C：0.77・1.43）。
       **片方ずつは、不安定**：状態の位置だけ：行列のノルム 4.4e6・6.1e6、最大値の増え方 8.7e4・1.0e5、誤差は格子とともに増える（4e47）。
       評価の位置だけ：行列のノルム 435・455（1 本目の K-C′ と同じ値）、最大値の増え方 93・95、誤差は格子とともに増える
  読み（流す前に固定した表）：**C：有界だが、界面の近くは 2 次に届かない（最大の誤差の次数 0.88・0.88）：候補 (i) は、打ち切りの条件の後ろを満たさない**

実行：python design/checks/343_h1_alpha2.py     （numpy。数分）
"""

import importlib.util
import itertools
import pathlib

import numpy as np

_here = pathlib.Path(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here.with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HM = _load("hm", "343_h1_models.py")
MO = HM.MO
EPS = np.finfo(float).eps
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def ints(lo, hi, a, b, ratio):
    """(∫ρ, ∫ρ x) over [lo, hi] (arrays): density 1 in [a, b) and its periodic images, 1/ratio elsewhere."""
    rl = 1.0 / ratio
    M, X = rl * (hi - lo), rl * 0.5 * (hi * hi - lo * lo)
    for k in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
        le, ri = np.maximum(lo, a + k), np.minimum(hi, b + k)
        ok = ri > le
        M = M + np.where(ok, (1.0 - rl) * (ri - le), 0.0)
        X = X + np.where(ok, (1.0 - rl) * 0.5 * (ri * ri - le * le), 0.0)
    return M, X


def geom(form, n, ratio, C, a, b):
    """mm, out, the mass centroids of the volumes and of the swept slabs, their geometric counterparts, and whether a slab is cut."""
    h = 1.0 / n
    d = np.arange(n)
    if form == "geo":
        mm, X = ints((d + 0.5) * h, (d + 1.5) * h, a, b, ratio)
        out, Xs = ints((d + 1.5) * h - C * h, (d + 1.5) * h, a, b, ratio)
        lo_s, hi_s = (d + 1.5) * h - C * h, (d + 1.5) * h
        cut = np.zeros(n, bool)
        for k in (-1.0, 0.0, 1.0, 2.0):
            for e in (a + k, b + k):
                cut |= (lo_s + 1e-14 < e) & (e < hi_s - 1e-14)
    else:
        i = np.arange(n + 1)
        Mc, Xc = ints(i * h, (i + 1) * h, a, b, ratio)
        Ms, Xsl = ints((i + 1) * h - C * h, (i + 1) * h, a, b, ratio)
        mm, X = 0.5 * (Mc[:-1] + Mc[1:]), 0.5 * (Xc[:-1] + Xc[1:])
        out, Xs = 0.5 * (Ms[:-1] + Ms[1:]), 0.5 * (Xsl[:-1] + Xsl[1:])
        cut = np.abs(Ms[:-1] - Ms[1:]) > 1e-9 * Ms[:-1]
        for k in (-1.0, 0.0, 1.0, 2.0):
            for e in (a + k, b + k):
                for j in (0, 1):
                    cut |= ((i[:-1] + 1 + j) * h - C * h + 1e-14 < e) & (e < (i[:-1] + 1 + j) * h - 1e-14)
    xc = (d + 1.0) * h
    return dict(mm=mm, out=out, xst=X / mm, xs=Xs / out, xc=xc, xsg=xc + 0.5 * (1.0 - C) * h, cut=cut)


def step(w, G, C, scheme):
    mm, out = G["mm"], G["out"]
    m1 = mm - out + np.roll(out, 1)
    a_, b_ = np.roll(w, -1) - w, w - np.roll(w, 1)
    base, _, mode = scheme.partition("-")
    xg = G["xst"] if mode in ("", "状態") and base in ("KCp", "S3") else G["xc"]
    xe = G["xs"] if mode in ("", "評価") and base in ("KCp", "S3") else G["xsg"]
    dD, dU = np.roll(xg, -1) - xg, xg - np.roll(xg, 1)
    dD, dU = np.where(dD <= 0, dD + 1.0, dD), np.where(dU <= 0, dU + 1.0, dU)
    disp = xe - xg
    if base in ("S3", "S3g"):
        d = disp * b_ / dU
    elif base in ("KCp", "KC"):
        gD, gU = np.minimum(1.0, np.roll(mm, -1) / mm), np.minimum(1.0, np.roll(mm, 1) / mm)
        w0 = (2.0 - C) / 3.0
        wa, wb = gD * (w0 + (1.0 - w0) * (1.0 - gU)), gU * ((1.0 - w0) + w0 * (1.0 - gD))
        beta = np.maximum(mm - out, 0.0) / out
        d = np.minimum(1.0, beta) * disp * (wa * a_ / dD + wb * b_ / dU)
    else:
        raise ValueError(scheme)
    wh = w + d
    return (mm * w - out * wh + np.roll(out * wh, 1)) / m1, m1


def exact(form, func, n, ratio, a, b):
    if form == "geo":
        m, P = HM.cell_moments(func, n, ratio, a, b, shift=0.5)
        return P / m
    return HM.dual_average(func, n, ratio, a, b)


smooth = lambda x: np.sin(2 * np.pi * x)                                       # noqa: E731
SHIFTS = (0.1, 0.35, 0.6, 0.85)
CONDS = [(r, c) for r in (10.0, 1e3, 1e6) for c in (0.25, 0.4)]


def lte(form, scheme, ratio, C, n):
    """max over the volumes near the interfaces of |e1| / (C h): the band [0.25 + s h, 0.625 + s h), the four shifts."""
    h = 1.0 / n
    worst = 0.0
    for sft in SHIFTS:
        a, b = 0.25 + sft * h, 0.625 + sft * h
        G = geom(form, n, ratio, C, a, b)
        w0 = exact(form, smooth, n, ratio, a, b)
        w1 = step(w0, G, C, scheme)[0]
        ex = exact(form, lambda x: smooth(x - C * h), n, ratio, a + C * h, b + C * h)
        near = G["cut"] | np.roll(G["cut"], 1)
        for e in (a, b):
            near |= np.abs(np.mod(G["xc"] - e + 0.5, 1.0) - 0.5) <= 3.5 * h
        worst = max(worst, float((np.abs(w1 - ex) / (C * h))[near].max()))
    return worst


def run(n, ratio, C, scheme, steps, a0, b0, func, form="dual"):
    h = 1.0 / n
    w = exact(form, lambda x: func(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    start = peak = np.abs(w).max()
    for _ in range(steps):
        w, _ = step(w, geom(form, n, ratio, C, a, b), C, scheme)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        peak = max(peak, np.abs(w).max() if np.isfinite(w).all() else np.inf)
    travel = steps * C * h
    ex = exact(form, lambda x: func(x - travel, a0), n, ratio, a0 + travel, b0 + travel)
    return peak / start, np.abs(w - ex)


def op_norm(ratio, off, scheme, form="dual"):
    n, C = HM.N3_, HM.C3_
    h = 1.0 / n
    a, b = (8 + off) * h, (24 + off) * h
    P = np.eye(n)
    m0 = geom(form, n, ratio, C, a, b)["mm"]
    best = 0.0
    for _ in range(HM.STEPS3_):
        G = geom(form, n, ratio, C, a, b)
        A = np.stack([step(col, G, C, scheme)[0] for col in np.eye(n)], axis=1)
        P = A @ P
        m1 = G["mm"] - G["out"] + np.roll(G["out"], 1)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.sqrt(m1)[:, None] * P / np.sqrt(m0)[None, :]
            best = max(best, float(np.linalg.norm(v, 2)) if np.isfinite(v).all() else np.inf)
        if not np.isfinite(best):
            break
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return best


def main():
    # ---- (C0)
    rng = np.random.default_rng(1)
    worst = 0.0
    for ratio, C, off in itertools.product((1.0, 1e3, 1e6), (0.25, 0.4), (0.0, 0.3)):
        n = 64
        a, b = (8 + off) / n, (24 + off) / n
        G = geom("dual", n, ratio, C, a, b)
        chk = MO.masses(n, ratio, C, "dual", a, b)
        w = rng.standard_normal(n)
        worst = max(worst, np.abs(G["mm"] - chk[0]).max() / chk[0].max(), np.abs(G["out"] - chk[1]).max() / chk[1].max(),
                    np.abs(step(w, G, C, "KC")[0] - HM.step(w, chk[0], chk[1], C, "KC")[0]).max())
    alpha = {(10.0, 0.25): (1.225e-2, 1.907), (10.0, 0.4): (8.670e-3, 1.743), (1e3, 0.25): (2.357e-2, 3.911), (1e3, 0.4): (1.120e-2, 5.662),
             (1e6, 0.25): (2.380e-2, 3907.0), (1e6, 0.4): (1.124e-2, 5667.0)}
    L = {(s_, r, c, n): lte("geo", s_, r, c, n) for s_ in ("S3", "S3g", "S3-状態", "S3-評価", "KC", "KCp", "KCp-状態", "KCp-評価")
         for (r, c) in CONDS for n in (512, 1024)}
    dev = max(max(abs(L[("S3", r, c, 1024)] / alpha[(r, c)][0] - 1.0), abs(L[("S3g", r, c, 1024)] / alpha[(r, c)][1] - 1.0)) for (r, c) in CONDS)
    expect("(C0)", worst <= 1e-12 and dev <= 0.01, "位置を考えない形と 1 本目の K-C の差 %.1e。S3・S3g と α の記録の相対の差 %.1e" % (worst, dev))
    # ---- (E7)
    cst = {(10.0, 0.25): (0.645, 1.91), (10.0, 0.4): (0.586, 1.74), (1e3, 0.25): (1.35, 4.43), (1e3, 0.4): (0.84, 5.66),
           (1e6, 0.25): (366.0, 4430.0), (1e6, 0.4): (571.0, 5670.0)}
    d7 = max(max(abs(L[("S3-状態", r, c, 1024)] / cst[(r, c)][0] - 1.0), abs(L[("S3-評価", r, c, 1024)] / cst[(r, c)][1] - 1.0)) for (r, c) in CONDS)
    for (r, c) in CONDS:
        print("   密度比 %-5g C = %.2f（N = 1024）：S3 %.4g、状態だけ %.4g、評価だけ %.4g、どちらも無し %.4g ｜ K-Cp %.4g → %.4g（p = %.2f）、状態だけ %.4g、評価だけ %.4g、K-C %.4g" % (
            r, c, L[("S3", r, c, 1024)], L[("S3-状態", r, c, 1024)], L[("S3-評価", r, c, 1024)], L[("S3g", r, c, 1024)],
            L[("KCp", r, c, 512)], L[("KCp", r, c, 1024)], np.log2(L[("KCp", r, c, 512)] / L[("KCp", r, c, 1024)]),
            L[("KCp-状態", r, c, 1024)], L[("KCp-評価", r, c, 1024)], L[("KC", r, c, 1024)]), flush=True)
    expect("(E7)", d7 <= 0.10, "監修の片方ずつの対照との相対の差の最大 %.3f" % d7)
    e6 = all(np.log2(L[("KCp", r, c, 512)] / L[("KCp", r, c, 1024)]) >= 0.8 and L[("KCp", r, c, 1024)] <= 0.1 * L[("KC", r, c, 1024)] for (r, c) in CONDS)
    expect("(E6)", e6, "K-Cp の局所の誤差：6 条件とも p ≥ 0.8、かつ K-C の 0.1 倍以下")
    # ---- (E1), (E3)
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    grow, dev1 = {}, {}
    for scheme, ratio in itertools.product(("KCp", "KCp-状態", "KCp-評価"), (1.0, 1e3, 1e6)):
        g_ = d_ = 0.0
        for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            w = np.sin(2 * np.pi * np.arange(1, n + 1) * h) + noise
            one = np.ones(n)
            a, b = (8 + off) * h, (24 + off) * h
            start = peak = np.abs(w).max()
            with np.errstate(over="ignore", invalid="ignore"):
                for _ in range(int(30 / C)):
                    G = geom("dual", n, ratio, C, a, b)
                    w, one = step(w, G, C, scheme)[0], step(one, G, C, scheme)[0]
                    a, b = a + C * h, b + C * h
                    if a >= 1.0:
                        a, b = a - 1.0, b - 1.0
                    peak = max(peak, np.abs(w).max() if np.isfinite(w).all() else np.inf)
                    d_ = max(d_, np.abs(one - 1.0).max() if np.isfinite(one).all() else np.inf)
            g_ = max(g_, peak / start)
        grow[(scheme, ratio)], dev1[(scheme, ratio)] = g_, d_
    for scheme in ("KCp", "KCp-状態", "KCp-評価"):
        print("   %-9s 最大値の増え方（密度比 1 / 1e3 / 1e6）：%s   一様な w のずれ：%s" % (
            scheme, " / ".join("%.6g" % grow[(scheme, r)] for r in (1.0, 1e3, 1e6)), " / ".join("%.1e" % dev1[(scheme, r)] for r in (1.0, 1e3, 1e6))))
    expect("(E1)", all(dev1[("KCp", r)] <= 10 * r * EPS for r in (1.0, 1e3, 1e6)), "K-Cp：一様な w のずれ ≤ 10 r ε")
    expect("(E3)", all(grow[("KCp", r)] <= 1.05 * grow[("KCp", 1.0)] for r in (1e3, 1e6)),
           "K-Cp の最大値の増え方 ÷ 密度比 1 の値：%.4g・%.4g" % (grow[("KCp", 1e3)] / grow[("KCp", 1.0)], grow[("KCp", 1e6)] / grow[("KCp", 1.0)]))
    # ---- (E2)
    nrm = {(s_, f, r, o): op_norm(r, o, s_, f) for s_, f in (("KCp", "dual"), ("KCp-状態", "dual"), ("KCp-評価", "dual"), ("KC", "dual"), ("KCp", "geo"))
           for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    for s_, f in (("KCp", "dual"), ("KCp-状態", "dual"), ("KCp-評価", "dual"), ("KC", "dual"), ("KCp", "geo")):
        print("   %-9s %-4s 行列のノルム：位置 0 で %s、0.3 h で %s" % (s_, f, " / ".join("%.6g" % nrm[(s_, f, r, 0.0)] for r in (1.0, 1e3, 1e6)),
                                                          " / ".join("%.6g" % nrm[(s_, f, r, 0.3)] for r in (1.0, 1e3, 1e6))), flush=True)
    e2 = all(nrm[("KCp", "dual", r, o)] <= 2.0 * nrm[("KCp", "dual", 1.0, o)] for r in (1e3, 1e6) for o in (0.0, 0.3)) and \
        all(nrm[("KCp", "dual", 1e6, o)] <= 2.0 * nrm[("KCp", "dual", 1e3, o)] for o in (0.0, 0.3))
    expect("(E2)", e2, "K-Cp の行列のノルム：密度比 1 の値の 2 倍以内、1e6 は 1e3 の 2 倍以内")
    # ---- (E4), (E5)
    C = 0.4
    grids = (64, 128, 256, 512, 1024)
    sm = lambda x, a: np.sin(2 * np.pi * x)                                     # noqa: E731
    kk = lambda x, a: np.sin(2 * np.pi * x) + 0.5 * HM.kink(x, a)               # noqa: E731
    err = {}
    for name, func in (("滑", sm), ("折", kk)):
        for scheme, ratio in itertools.product(("KC", "KCp", "KCp-状態", "KCp-評価"), (1e3, 1e6)):
            if name == "折" and scheme in ("KCp-状態", "KCp-評価"):
                continue
            for nn in grids:
                with np.errstate(over="ignore", invalid="ignore"):
                    e = run(nn, ratio, C, scheme, int(0.37 * nn / C), 0.2, 0.6, func)[1]
                err[(name, scheme, ratio, nn)] = (float(e.mean()), float(e.max()))
            print("   %s %-9s 密度比 %-5g L1 %s  最大 %s" % (name, scheme, ratio, " ".join("%.2e" % err[(name, scheme, ratio, q)][0] for q in grids),
                                                      " ".join("%.2e" % err[(name, scheme, ratio, q)][1] for q in grids)), flush=True)

    def od(name, s_, r, k):
        x, y = err[(name, s_, r, 512)][k], err[(name, s_, r, 1024)][k]
        return float(np.log2(x / y)) if np.isfinite(x) and np.isfinite(y) and y > 0 else float("nan")
    om, ol = [od("滑", "KCp", r, 1) for r in (1e3, 1e6)], [od("滑", "KCp", r, 0) for r in (1e3, 1e6)]
    q = err[("滑", "KCp", 1e3, 512)][1] / err[("滑", "KC", 1e3, 512)][1]
    expect("(E4)", all(0.9 <= v <= 1.6 for v in om) and all(v >= 1.7 for v in ol) and q <= 0.5,
           "滑らかな場：K-Cp の次数 最大 %.2f・%.2f、L1 %.2f・%.2f（K-C：最大 %.2f、L1 %.2f）。K-Cp ÷ K-C の最大の誤差（N = 512）%.3g" % (
               om[0], om[1], ol[0], ol[1], od("滑", "KC", 1e3, 1), od("滑", "KC", 1e3, 0), q))
    print("(E5) 記録：折れのある場の次数（512 → 1024）K-Cp 最大 %.2f・%.2f、L1 %.2f・%.2f（K-C：%.2f・%.2f）。片方ずつ（滑らかな場、密度比 1e3）：状態だけ 最大 %.2f・L1 %.2f、評価だけ 最大 %.2f・L1 %.2f" % (
        od("折", "KCp", 1e3, 1), od("折", "KCp", 1e6, 1), od("折", "KCp", 1e3, 0), od("折", "KCp", 1e6, 0), od("折", "KC", 1e3, 1), od("折", "KC", 1e3, 0),
        od("滑", "KCp-状態", 1e3, 1), od("滑", "KCp-状態", 1e3, 0), od("滑", "KCp-評価", 1e3, 1), od("滑", "KCp-評価", 1e3, 0)))
    bad = (not e2) or any((v != v) or v < 0 for v in om)
    if bad:
        word = "A：位置の扱いを入れた K-C は、質量のノルムで増える（または不安定）：候補 (i) は不成立。ここで止める"
    elif min(om) >= 1.8:
        word = "B：候補 (i) は、1 次元の模型で、打ち切りの条件の両方を満たす"
    else:
        word = "C：有界だが、界面の近くは 2 次に届かない（最大の誤差の次数 %.2f・%.2f）：候補 (i) は、打ち切りの条件の後ろを満たさない" % (om[0], om[1])
    print("読み（流す前に固定した表）：%s" % word)
    print("全て当たり" if OK[0] else "外れあり")


if __name__ == "__main__":
    main()
