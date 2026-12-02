"""design/180（6 本目。V-5b：S1 の中の輸送の時間の形を、保存・有界性の形を保ったまま、時間 2 次にする。#180 の F の指示 2026-12-02、行 G2）。
1 次元の二相の模型だけ（numpy・scipy。ソルバーは動かさない）。**予測・読み・選ぶ決まりは、流す前に、このコミットに固定して push する。**

模型   横の速度 w(x, t)。1 次元・周期。密度の帯（重い相、密度 1。軽い相 1/r）が、一様な速さ U = 1 で並進する。
       ρ (w_t + U w_x) = (μ w_x)_x。算術の双対の質量（試作と同じ作り：`343_h1_alpha2.ints`）、質量の流束は掃過の区間の厳密な質量。
       粘性は、双対の制御体積の流束の形 (L w)_d = [μ_{d+1}(w_{d+1} − w_d) − μ_d (w_d − w_{d−1})]/h、μ_k はセル k の調和平均（体積率で）。
       厳密解：二層のせん断の固有モード（界面で w と μ w_x が連続。界面に折れ）× e^{−λt}、並進つき。
S1     P ：(M⁰ − (τ/2) L⁰) U^h = M⁰ (uⁿ + (τ/2)(−A_P(uⁿ)))。A_P は、輸送の Δt → 0 の作用素（ノート159 の条件 3）
       T ：u⋆（下の形）。a = (u⋆ − uⁿ)/τ
       C1・C2：(M² − γτ L²) U₁ = M² (uⁿ + γτ a)、k₁ = (U₁ − uⁿ)/(γτ)、(M² − γτ L²) U₂ = M² (uⁿ + (1 − γ)τ k₁ + γτ a)。γ = 1 − 1/√2。質量と粘性は、輸送の後の配置
運ぶ値の土台   ũ：移流の半ステップを含まない、時間の中心の状態（ノート161 の T3：圧力・粘性・力の半ステップ）
       ũ_a = uⁿ + (τ/2) G_h = U^h + (τ/2) A_P(uⁿ)（予測の段の増分から、移流の分を引く：追加の求解なし。ノート161 の V1）
       ũ_b：(M⁰ − (τ/2) L⁰) ũ_b = M⁰ uⁿ（移流の率を入れない、連成の半ステップ：求解が 1 つ増える）
輸送の形（ĉ(q)：面の運ぶ値。K-A = 内部の面は 3 点の放物線の掃過の区間の平均、帯の面は提供側の値：design/180 の 5 本目。θ_e = min(θ_提供側, θ_受け取る側)、
          θ_X = min(m⁰, m²)_X / max(m⁰, m²)_X）
       donor   m² u⋆ = m⁰ uⁿ − Δ(𝓜 uⁿ_提供側)                          （いまの試作）
       KA      m² u⋆ = m⁰ uⁿ − Δ(𝓜 ĉ_KA(uⁿ))                           （V-5a）
       V1N     u⋆ = uⁿ + T_KA(ũ_a) − ũ_a                                 （ノート161 の診断の変種：加速度の形。保存しない）
       **P1a・P1b  m² u⋆ = m⁰ uⁿ − Δ(𝓜 ĉ_KA(ũ))                          （保存する形。制限なし。ũ = ũ_a・ũ_b）**
       **P2a・P2b  m² u⋆ = m² T_KA(uⁿ) − Δ(𝓜 θ_e [ĉ_KA(ũ)_e − ĉ_KA(uⁿ)_e])   （保存する形。質量が変わる面で、いまの有界な輸送に戻す）**
       C2      m² u⋆ = m⁰ uⁿ − Δ(𝓜 U^h_提供側)                          （design/319 の 17.2c の対照）
       C1      m² u⋆ = m² T_donor(uⁿ) − Δ(𝓜 θ_e [U^h − uⁿ]_提供側)       （同、17.2c の候補）
       質量が変わらない所（θ = 1）では P1 = P2。密度比 1 では、さらに V1N = P1a。

行と予測（強さつき）
  (S0) 道具：密度比 1 で、P1a・P2a・V1N が同じ値（1e-11）。一様な w = 1 が、全ての形で保たれる（1e-10）
  (S1) 単相（密度比 1、粘度一様 ν = 2e-3、w₀ = sin 2πx + 0.5 cos 4πx、T = 0.25、Δt₀ = T/128 から半分ずつ 4 本、N = 128・256）の、Δt に比例する成分の型
       （design/319 の 19.1 節：`319_dt_coefficient.classify`。全ての制御体積、最大と L2）：
       donor・KA は (b)。C2 は (0)。**V1N・P1a・P1b・P2a・P2b は (0) か (a)**（中〜強：ノート161 の測定と式）
  (S2) 保存（密度比 1e3）：総運動量の変化（相対）が、V1N 以外は 1e-11 以下。V1N は 1e-8 以上（強い）
  (S3) 二相（密度比 1e3、μ_H = 2e-3、粘度比 55：Y5 の物性。帯 [0.25, 0.625) から。T = 0.25。同じ Δt の列、N = 128・256）の型。領域は、終わりの時刻の界面から
       4/128 以内を「帯」、それ以外を「重い相の内部」「軽い相の内部」。最大のノルム
       予測：**P1b の重い相の内部は (0) か (a)**（弱い〜中）。KA の重い相の内部は (0) でない（中：T3 が残る）。ほかは予測しない（記録）
  (S4) **安定な範囲**（design/319 の 0.0a 節の決まり 7：新しい輸送の時間の形を勧める前に、高い密度比の多ステップの安定の行）
       N = 64、T = 1（1 周）、密度比 1e3・1e4・1e5・1e6 × C = 0.125・0.25・0.5 × 物性 2 通り（Y5：μ_H = 2e-3・粘度比 55。弱い粘性：μ_H = 1e-5・粘度比 55）の 24 条件。
       初めの値は、固有モード + 1e-3 の乱れ。「通る」＝ 終わりまで有限で、max|w| の全時間の最大が、max(初めの最大, 同じ条件の donor の値) の 1.05 倍以内、
       かつ、質量の内積のエネルギーの全時間の最大が、初めの値の 1.01 倍以内
       予測：donor・KA は 24 条件とも通る（中）。C2 は、密度比 1e5 以上のどこかで通らない（中：H1 の模型）。P1a・P1b・P2a・P2b・C1・V1N は予測しない
  (S5) 記録：密度比 1e3、C = 0.25 で N = 64・128・256 と細かくしたときの、厳密解との差（内部の L2、帯の最大）と次数
選ぶ決まり（流す前に固定）
  **V-5b の候補に残す形**＝ P1a・P1b・P2a・P2b のうち、(S0)・(S2) を満たし、(S1) で (0) か (a)、(S4) の 24 条件を全て通るもの。
  残る形が無ければ、「この模型で成立する形は無い」と書き、どの条件で落ちたかを並べる（候補を足さない）。
  残る形が 3 つ以上なら、(S3) の重い相の内部が (0) か (a) のものを先に、次に ũ_a（求解が増えない）を先にして、2 つまで。
限界   1 次元・1 回の掃過・格子にそろう界面・一様な並進・横の速度だけ（圧力の射影が無い：連成の段は粘性だけ）。逐次の掃過の T2、射影の拘束、斜めの界面、
       表面張力・重力は、この模型に無い。運ぶ速度は一様で、予測の段の U^h を運ぶ速度に使う所（T4）は、見ていない。

実行：python design/checks/180_v5b_time_form.py [--workers 12]     （BLAS のスレッド 1 で約 1 分）
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 並列の数だけ BLAS のスレッドが立つと、30 分でも終わらない（記録：design/180 の 6 本目の 4 節）
    os.environ.setdefault(_k, "1")

import importlib.util
import itertools
import pathlib
import sys

import numpy as np

_here = pathlib.Path(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here.with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A2 = _load("a2", "343_h1_alpha2.py")
HM = A2.HM
DC = _load("dc", "319_dt_coefficient.py")
GAM = 1.0 - 1.0 / np.sqrt(2.0)
FORMS = ("donor", "KA", "V1N", "P1a", "P1b", "P2a", "P2b", "C2", "C1")
A0, B0 = 0.25, 0.625
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def n3_delta(a, b, C):
    return (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)


def setup(n, ratio, C, a, b, muH, muL):
    h = 1.0 / n
    i = np.arange(n + 1)
    Mc, _ = A2.ints(i * h, (i + 1) * h, a, b, ratio)
    Ov, _ = A2.ints(i * h, (i + 1) * h, a, b, 1e300)
    f = np.clip(Ov / h, 0.0, 1.0)
    mu = 1.0 / (f / muH + (1.0 - f) / muL)
    Ms, _ = A2.ints((i + 1) * h - C * h, (i + 1) * h, a, b, ratio)
    eps = 1e-9 * h
    rf = A2.ints((i + 1) * h - eps, (i + 1) * h, a, b, ratio)[0] / eps
    d = np.arange(n)
    L = np.zeros((n, n))
    L[d, d] = -(mu[1:] + mu[:-1]) / h
    L[d, (d + 1) % n] += mu[1:] / h
    L[d, (d - 1) % n] += mu[:-1] / h
    m = Mc[:-1]
    uni = (np.abs(np.roll(m, 1) - m) <= 1e-12 * m) & (np.abs(np.roll(m, -1) - m) <= 1e-12 * m)
    cv = uni & np.roll(uni, -1)
    return dict(mm=0.5 * (Mc[:-1] + Mc[1:]), out=0.5 * (Ms[:-1] + Ms[1:]), rate=0.5 * (rf[:-1] + rf[1:]), L=L,
                inner=cv & np.roll(cv, 1) & np.roll(cv, -1))


def carried(q, G, C, kind):
    if kind == "donor":
        return q
    return q + np.where(G["inner"], n3_delta(np.roll(q, -1) - q, q - np.roll(q, 1), C), 0.0)


def transport(q, G0, m2, C, kind):
    F = G0["out"] * carried(q, G0, C, kind)
    return (G0["mm"] * q - F + np.roll(F, 1)) / m2


def rate(q, G0, kind):
    """−A_P(q): the Δt → 0 operator of the transport (U = 1)."""
    Fo = G0["rate"] * carried(q, G0, 0.0, kind)
    return (-(Fo - np.roll(Fo, 1)) + q * (G0["rate"] - np.roll(G0["rate"], 1))) / G0["mm"]


def s1_step(u, n, ratio, C, a, b, props, form):
    h = 1.0 / n
    tau = C * h
    G0, G2 = setup(n, ratio, C, a, b, *props), setup(n, ratio, C, a + C * h, b + C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    base = "donor" if form in ("donor", "C1", "C2") else "KA"
    AP = rate(u, G0, base)
    P0 = np.diag(m0) - 0.5 * tau * G0["L"]
    Uh = np.linalg.solve(P0, m0 * (u + 0.5 * tau * AP))
    th = np.minimum(m0, m2) / np.maximum(m0, m2)
    the = np.minimum(th, np.roll(th, -1))

    def flux_div(val):
        F = G0["out"] * val
        return (F - np.roll(F, 1)) / m2
    if form in ("donor", "KA"):
        us = transport(u, G0, m2, C, base)
    else:
        if form.endswith("b"):
            ut = np.linalg.solve(P0, m0 * u)
        else:
            ut = Uh - 0.5 * tau * AP
        if form == "V1N":
            us = u + transport(ut, G0, m2, C, "KA") - ut
        elif form in ("P1a", "P1b"):
            us = m0 * u / m2 - flux_div(carried(ut, G0, C, "KA"))
        elif form in ("P2a", "P2b"):
            us = transport(u, G0, m2, C, "KA") - flux_div(the * (carried(ut, G0, C, "KA") - carried(u, G0, C, "KA")))
        elif form == "C2":
            us = m0 * u / m2 - flux_div(Uh)
        elif form == "C1":
            us = transport(u, G0, m2, C, "donor") - flux_div(the * (Uh - u))
        else:
            raise ValueError(form)
    acc = (us - u) / tau
    P2 = np.diag(m2) - GAM * tau * G2["L"]
    U1 = np.linalg.solve(P2, m2 * (u + GAM * tau * acc))
    k1 = (U1 - u) / (GAM * tau)
    return np.linalg.solve(P2, m2 * (u + (1.0 - GAM) * tau * k1 + GAM * tau * acc)), m2


def mode(ratio, muH, muL):
    """The slowest non-uniform even mode of the two-layer shear: (lambda, kH, kL)."""
    from scipy.optimize import brentq
    lH, lL = 0.5 * (B0 - A0), 0.5 * (1.0 - (B0 - A0))
    nuH, nuL = muH, muL * ratio

    def F(lam):
        kH, kL = np.sqrt(lam / nuH), np.sqrt(lam / nuL)
        return muH * kH * np.tan(kH * lH) + muL * kL * np.tan(kL * lL)
    poles = sorted([nuH * ((j + 0.5) * np.pi / lH) ** 2 for j in range(4)] + [nuL * ((j + 0.5) * np.pi / lL) ** 2 for j in range(4)])
    grid = [1e-12] + poles
    for lo, hi in zip(grid[:-1], grid[1:]):
        x0, x1 = lo * (1 + 1e-9) + 1e-14, hi * (1 - 1e-9)
        if F(x0) * F(x1) < 0:
            lam = brentq(F, x0, x1, xtol=1e-15, rtol=1e-14)
            return lam, np.sqrt(lam / nuH), np.sqrt(lam / nuL)
    raise RuntimeError("no mode")


def shape(x, a, md):
    lam, kH, kL = md
    lH, lL = 0.5 * (B0 - A0), 0.5 * (1.0 - (B0 - A0))
    xi = np.mod(x - (a + lH) + 0.5, 1.0) - 0.5
    heavy = np.abs(xi) < lH
    return np.where(heavy, np.cos(kH * xi) / np.cos(kH * lH), np.cos(kL * (np.abs(xi) - 0.5)) / np.cos(kL * lL))


def run(args):
    """Returns the final field, the largest |w|, the largest energy ratio, the momentum change, finiteness."""
    n, ratio, C, steps, props, form, init = args
    h = 1.0 / n
    a, b = A0, B0
    if init == "smooth":
        x = (np.arange(n) + 1.0) * h
        u = np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    elif init == "one":
        u = np.ones(n)
    else:
        md = mode(ratio if init != "mode3" else 1e3, props[0], props[1] if init != "mode3" else props[0] / 55.0)
        u = HM.dual_average(lambda x: shape(x, a, md), n, ratio, a, b)
        if init in ("noisy", "mode3"):
            u = u + 1e-3 * np.random.default_rng(0).standard_normal(n)
    m = setup(n, ratio, C, a, b, *props)["mm"]
    p0, e0, w0 = float((m * u).sum()), float((m * u * u).sum()), float(np.abs(u).max())
    wmax, emax, ok = w0, 1.0, True
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            u, m = s1_step(u, n, ratio, C, a, b, props, form)
            if not np.isfinite(u).all():
                ok = False
                break
            a, b = a + C * h, b + C * h
            wmax, emax = max(wmax, float(np.abs(u).max())), max(emax, float((m * u * u).sum()) / e0)
    dp = abs(float((m * u).sum()) - p0) / float((m * np.abs(u)).sum() + 1e-300) if ok else np.inf
    return args, dict(u=u, wmax=wmax / w0, emax=emax, dp=dp, ok=ok, a=a, b=b)


def regions(n, a, b):
    h = 1.0 / n
    x = (np.arange(n) + 1.0) * h
    dist = np.minimum(np.abs(np.mod(x - a + 0.5, 1.0) - 0.5), np.abs(np.mod(x - b + 0.5, 1.0) - 0.5))
    band = dist <= 4.0 / 128 + 1e-12
    heavy = np.mod(x - a, 1.0) < (b - a)
    return {"帯": band, "重い相の内部": heavy & ~band, "軽い相の内部": ~heavy & ~band, "全体": np.ones(n, bool)}


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    T = 0.25
    Y5 = (2e-3, 2e-3 / 55.0)
    WEAK = (1e-5, 1e-5 / 55.0)
    ONE = (2e-3, 2e-3)
    jobs = []
    for form in FORMS:
        for n in (128, 256):
            for k in range(4):
                steps = 128 * 2**k
                jobs.append((n, 1.0, T * n / steps, steps, ONE, form, "smooth"))
                jobs.append((n, 1e3, T * n / steps, steps, Y5, form, "mode"))
        jobs.append((64, 1e3, 0.25, 64, Y5, form, "one"))
        for n in (64, 128, 256):
            jobs.append((n, 1e3, 0.25, int(T * n / 0.25), Y5, form, "mode"))
        for ratio, C, props in itertools.product((1e3, 1e4, 1e5, 1e6), (0.125, 0.25, 0.5), (Y5, WEAK)):
            jobs.append((64, ratio, C, int(round(64 / C)), (props[0], props[1]), form, "mode3"))
    jobs = list(dict.fromkeys(jobs))
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(run, jobs, chunksize=4))

    # ---- (S0)
    same = max(np.abs(res[(128, 1.0, T * 128 / 256, 256, ONE, f, "smooth")]["u"] - res[(128, 1.0, T * 128 / 256, 256, ONE, "P1a", "smooth")]["u"]).max()
               for f in ("P2a", "V1N"))
    one = max(np.abs(res[(64, 1e3, 0.25, 64, Y5, f, "one")]["u"] - 1.0).max() if res[(64, 1e3, 0.25, 64, Y5, f, "one")]["ok"] else np.inf for f in FORMS)
    expect("(S0)", same <= 1e-11 and one <= 1e-10, "密度比 1 で P1a・P2a・V1N の差 %.1e。一様な w のずれの最大 %.1e" % (same, one))

    # ---- (S1), (S3)
    dt0 = T / 128

    def types(ratio, props, init, form):
        out = {}
        fields = {n: [res[(n, ratio, T * n / (128 * 2**k), 128 * 2**k, props, form, init)] for k in range(4)] for n in (128, 256)}
        if not all(r["ok"] for n in fields for r in fields[n]):
            return {reg: "（非有限）" for reg in ("帯", "重い相の内部", "軽い相の内部", "全体")}, {}
        info = {}
        for reg in ("帯", "重い相の内部", "軽い相の内部", "全体"):
            sel = {n: regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
            cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
            fl = [DC.noise_floor(c[3], c[3]) for c in cf]
            for kind in ("max", "L2"):
                c = DC.classify(cf[0], cf[1], dt0, floors=fl, kind=kind)
                out[(reg, kind)] = c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else "")
                info[(reg, kind)] = c
        return out, info
    print("(S1) 単相（密度比 1）の型（全ての制御体積）")
    s1 = {}
    for f in FORMS:
        t, _ = types(1.0, ONE, "smooth", f)
        s1[f] = (t.get(("全体", "max"), "?"), t.get(("全体", "L2"), "?"))
        print("   %-5s 最大：%s  L2：%s" % (f, s1[f][0], s1[f][1]), flush=True)
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")                 # noqa: E731
    e1 = all(s1[f][q].startswith("(b)") for f in ("donor", "KA") for q in (0, 1)) and all(s1["C2"][q].startswith("(0)") for q in (0, 1)) \
        and all(good(s1[f][q]) for f in ("V1N", "P1a", "P1b", "P2a", "P2b") for q in (0, 1))
    expect("(S1)", e1, "donor・KA は (b)、C2 は (0)、V1N・P1a・P1b・P2a・P2b は (0) か (a)")
    print("(S3) 二相（密度比 1e3、Y5 の物性）の型（最大のノルム。括弧は L2）")
    s3 = {}
    for f in FORMS:
        t, _ = types(1e3, Y5, "mode", f)
        s3[f] = t
        print("   %-5s %s" % (f, "  ".join("%s：%s（%s）" % (reg, t.get((reg, "max"), t.get(reg, "?")), t.get((reg, "L2"), "")) for reg in ("重い相の内部", "軽い相の内部", "帯"))), flush=True)
    w_p1b, w_ka = s3["P1b"].get(("重い相の内部", "max"), "?"), s3["KA"].get(("重い相の内部", "max"), "?")
    expect("(S3)", good(w_p1b) and not w_ka.startswith("(0)"), "P1b の重い相の内部：%s。KA の重い相の内部：%s" % (w_p1b, w_ka))

    # ---- (S2)
    dps = {f: max(res[(n, 1e3, T * n / (128 * 2**k), 128 * 2**k, Y5, f, "mode")]["dp"] for n in (128, 256) for k in range(4)) for f in FORMS}
    print("(S2) 総運動量の変化（相対、最大）：%s" % "  ".join("%s %.1e" % (f, dps[f]) for f in FORMS))
    expect("(S2)", all(dps[f] <= 1e-11 for f in FORMS if f != "V1N") and dps["V1N"] >= 1e-8, "V1N 以外は 1e-11 以下、V1N は 1e-8 以上")

    # ---- (S4)
    print("(S4) 安定な範囲（N = 64、T = 1。24 条件のうち通った数と、通らなかった条件）")
    passed = {}
    for f in FORMS:
        bad = []
        for ratio, C, props in itertools.product((1e3, 1e4, 1e5, 1e6), (0.125, 0.25, 0.5), (Y5, WEAK)):
            key = (64, ratio, C, int(round(64 / C)), (props[0], props[1]), f, "mode3")
            r, rd = res[key], res[key[:5] + ("donor", "mode3")]
            lim = 1.05 * max(1.0, rd["wmax"] if rd["ok"] else 1.0)
            if not (r["ok"] and r["wmax"] <= lim and r["emax"] <= 1.01):
                bad.append("r=%g,C=%g,%s：%s" % (ratio, C, "Y5" if props is Y5 else "弱", "非有限" if not r["ok"] else "max %.3g、E %.3g" % (r["wmax"], r["emax"])))
        passed[f] = 24 - len(bad)
        print("   %-5s %2d / 24%s" % (f, passed[f], "" if not bad else "  通らない：" + "；".join(bad[:6]) + (" …（ほか %d）" % (len(bad) - 6) if len(bad) > 6 else "")), flush=True)
    c2_high = any(not (res[(64, ratio, C, int(round(64 / C)), (p[0], p[1]), "C2", "mode3")]["ok"]
                       and res[(64, ratio, C, int(round(64 / C)), (p[0], p[1]), "C2", "mode3")]["emax"] <= 1.01
                       and res[(64, ratio, C, int(round(64 / C)), (p[0], p[1]), "C2", "mode3")]["wmax"] <= 1.05 * max(1.0, res[(64, ratio, C, int(round(64 / C)), (p[0], p[1]), "donor", "mode3")]["wmax"]))
                  for ratio in (1e5, 1e6) for C in (0.125, 0.25, 0.5) for p in (Y5, WEAK))
    expect("(S4)", passed["donor"] == 24 and passed["KA"] == 24 and c2_high, "donor・KA は 24 条件とも通る。C2 は、密度比 1e5 以上のどこかで通らない")

    # ---- (S5)
    md = mode(1e3, *Y5)
    print("(S5) 記録：厳密解との差（密度比 1e3、C = 0.25、N = 64・128・256）")
    for f in FORMS:
        row = []
        for n in (64, 128, 256):
            r = res[(n, 1e3, 0.25, int(T * n / 0.25), Y5, f, "mode")]
            if not r["ok"]:
                row.append((np.nan, np.nan))
                continue
            ex = np.exp(-md[0] * T) * HM.dual_average(lambda x: shape(x, r["a"], md), n, 1e3, r["a"], r["b"])
            reg = regions(n, r["a"], r["b"])
            e = np.abs(r["u"] - ex)
            row.append((float(np.sqrt((e[~reg["帯"]] ** 2).mean())), float(e[reg["帯"]].max())))
        print("   %-5s 内部の L2 %s（次数 %.2f）  帯の最大 %s（次数 %.2f）" % (
            f, " ".join("%.2e" % v[0] for v in row), np.log2(row[1][0] / row[2][0]), " ".join("%.2e" % v[1] for v in row), np.log2(row[1][1] / row[2][1])), flush=True)

    # ---- the selection rule
    keep = [f for f in ("P1a", "P1b", "P2a", "P2b") if same <= 1e-11 and one <= 1e-10 and dps[f] <= 1e-11 and all(good(s1[f][q]) for q in (0, 1)) and passed[f] == 24]
    if not keep:
        print("選ぶ決まり：この模型で成立する形は無い（P1a・P1b・P2a・P2b の、通った条件の数：%s）" % "・".join("%s %d" % (f, passed[f]) for f in ("P1a", "P1b", "P2a", "P2b")))
    else:
        keep.sort(key=lambda f: (0 if good(s3[f].get(("重い相の内部", "max"), "?")) else 1, 0 if f.endswith("a") else 1))
        print("選ぶ決まり：候補に残す形：%s%s" % ("・".join(keep[:2]), "" if len(keep) <= 2 else "（決まりで外れた形：%s）" % "・".join(keep[2:])))
    print("全て当たり" if OK[0] else "外れあり")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 16)
