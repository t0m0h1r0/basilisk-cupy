"""design/180（V-5b）：粘度の跳びがある二相で、P1b の軽い相の内部に残る Δt 型の誤差が、**どこの・何の**局所の誤差から来るかの帰属
（F の依頼 2026-12-02、行 G2）。新しい形・直しは足さない。**予測・読みは、流す前に、このコミットに固定して push する。**

式（静止した界面）  U = 0 なら、質量の流束は 0、m⁰ = m²、P1b の u⋆ = T(ũ) + (m⁰/m²)(uⁿ − ũ) = uⁿ（輸送は恒等）。修正の段は、
    定数の行列の線形の系 M u' = L u の SDIRK2 そのもので、格子を固定すれば Δt の 2 次（粘度の跳びがあっても）。したがって、
    **静止した粘度の跳びは、Δt の 1 次を残さない**（式。A の診断の S1 の「重い相の内部・帯が (0)」と同じ向き）。以下は界面が動く場合。
方法（線形の重ね合わせ）  模型は u について線形なので、全体の誤差 e は e^{n+1} = S e^n + d^n（d^n は、厳密解に 1 ステップを当てた
    時の局所の誤差 d^n = S1(u_ex^n) − u_ex^{n+1}）。ある成分・ある場所の d を毎ステップ引いた解を作ると、その成分の寄与だけが消える。
    引く物（変種）：
      none   引かない（`180_v5b_time_form.py` の (S3) の P1b と同じ値になること：道具）
      all    d の全部（解が厳密解に一致すること：道具。最大の差 1e-9 以下）
      T      d_T = S1(u_ex) − S1(u_ex で、u⋆ を「厳密解の純粋な並進」に置き換えた物)：輸送の u⋆ の誤差が作る分
      C      d_C = d − d_T：輸送が厳密でも残る分（半ステップ・修正の段の構造）
      Z      d のうち、このステップで質量が変わる制御体積（界面が通る所）の成分
      K      d のうち、K-A の帯の面に接する制御体積（Z を除く）の成分
      LI     d のうち、軽い相の内部（Z・K を除く、軽い相の側）の成分
      HI     d のうち、重い相の内部（同、重い相の側）の成分
    Z・K・LI・HI は、全ての制御体積の分割。T + C = 全部。
行    密度比 1e3・粘度比 55（Y5）、P1b。決まりは (S3) と同じ（T = 0.25、Δt₀ = T/128 から 4 本、N = 128・256、最大のノルム〔L2〕）。
読み（固定。軽い相の内部の語で）
  成分 X を引いて (0) か (a)、または NOISE（粗・細とも：Δt に依る差が丸めまで消えた）→ 「X が源（引くと消える）」。
  (b) のまま → 「X は源でない（引いても残る）」。それ以外（定まらない・(c)・線の間）→ 書かない。
  場所（Z・K・LI・HI）と種類（T・C）を、別々に読む。2 つ以上が「源」なら、そのまま並べる（1 つに絞らない）。
予測（中〜弱）：(A1) T を引くと消える（輸送の u⋆ の側）。(A2) C を引いても (b) のまま。(A3) Z か K を引くと消える。
               (A4) LI を引いても (b) のまま（その場の源ではない）。
記録：各変種の、3 つの領域の語と Δt の係数の大きさ a（N = 256）。
実行：python design/checks/180_v5b_lte_attribution.py [--workers 12]   （1〜2 分）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import math                    # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

import numpy as np             # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T, RATIO, PROPS = 0.25, 1e3, (2e-3, 2e-3 / 55.0)
REG = ("重い相の内部", "軽い相の内部", "帯")
VARIANTS = ("none", "all", "T", "C", "Z", "K", "LI", "HI")


def step(u, n, C, a, b, us_override=None):
    """One S1 step with P1b (as V.s1_step); optionally with the transported state replaced. Returns (u_new, sets)."""
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, RATIO, C, a, b, *PROPS), V.setup(n, RATIO, C, a + C * h, b + C * h, *PROPS)
    m0, m2 = G0["mm"], G2["mm"]
    if us_override is None:
        ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * G0["L"], m0 * u)
        F = G0["out"] * V.carried(ut, G0, C, "KA")
        us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    else:
        us = us_override
    acc = (us - u) / tau
    P2 = np.diag(m2) - V.GAM * tau * G2["L"]
    U1 = np.linalg.solve(P2, m2 * (u + V.GAM * tau * acc))
    k1 = (U1 - u) / (V.GAM * tau)
    new = np.linalg.solve(P2, m2 * (u + (1.0 - V.GAM) * tau * k1 + V.GAM * tau * acc))
    Z = np.abs(m2 - m0) > 1e-12 * m0
    band_face = ~G0["inner"] | ~G2["inner"]                    # carried value at face i (CV i -> i+1) is the donor's
    K = (band_face | np.roll(band_face, 1)) & ~Z
    x = (np.arange(n) + 1.0) * h
    heavy = np.mod(x - (a + C * h), 1.0) < (b - a)
    return new, {"Z": Z, "K": K, "LI": ~heavy & ~Z & ~K, "HI": heavy & ~Z & ~K}


def job(args):
    n, k, var = args
    steps = 128 * 2 ** k
    C = T * n / steps
    h = 1.0 / n
    md = V.mode(RATIO, *PROPS)
    lam = md[0]
    a, b = V.A0, V.B0
    ex = lambda aa, bb, t: V.HM.dual_average(lambda x: V.shape(x, aa, md), n, RATIO, aa, bb) * math.exp(-lam * t)   # noqa: E731
    u = ex(a, b, 0.0)
    t = 0.0
    tau = C * h
    for _ in range(steps):
        new, _ = step(u, n, C, a, b)
        if var != "none":
            u0, u1 = ex(a, b, t), ex(a + C * h, b + C * h, t + tau)
            s_full, sets = step(u0, n, C, a, b)
            d = s_full - u1
            if var in ("T", "C"):
                us_exact = ex(a + C * h, b + C * h, t)          # pure translation of the exact state (no decay)
                s_exT, _ = step(u0, n, C, a, b, us_override=us_exact)
                dT = s_full - s_exT
                sub = dT if var == "T" else d - dT
            elif var == "all":
                sub = d
            else:
                sub = np.where(sets[var], d, 0.0)
            new = new - sub
        u = new
        a, b, t = a + C * h, b + C * h, t + tau
    return args, dict(u=u, a=a, b=b, err=float(np.abs(u - ex(a, b, t)).max()))


def row(res, var):
    fields = {n: [res[(n, k, var)] for k in range(4)] for n in (128, 256)}
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        w = []
        for kind in ("max", "L2"):
            c = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind=kind)
            w.append(c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else ""))
            if kind == "max":
                a, noise = c["info"][1]["a"], (c["coarse"] == c["fine"] == "NOISE")
        out[reg] = (w[0], w[1], a, noise)
    return out


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, k, v) for n in (128, 256) for k in range(4) for v in VARIANTS]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=1))
    tab = {v: row(res, v) for v in VARIANTS}
    for v in VARIANTS:
        print("%-5s " % v + "  ".join("%s：%s〔%s〕 a = %.3e" % (reg, *tab[v][reg][:3]) for reg in REG), flush=True)
    err_all = max(res[(n, k, "all")]["err"] for n in (128, 256) for k in range(4))
    print("道具：all で厳密解との差の最大 %.1e（1e-9 以下なら当たり）：%s" % (err_all, "当たり" if err_all <= 1e-9 else "外れ"))
    print("道具：none の軽い相の内部：%s（(S3) の P1b：(b) Δt 型（s = 1.29））" % tab["none"]["軽い相の内部"][0])

    def read(v):
        w, _, _, noise = tab[v]["軽い相の内部"]
        if noise or w.startswith("(0)") or w.startswith("(a)"):
            return "源（引くと消える）"
        if w.startswith("(b)"):
            return "源でない（引いても残る）"
        return "書かない"
    for v in VARIANTS[2:]:
        print("読み %-3s：%s" % (v, read(v)))
    hits = {"A1": read("T").startswith("源（"), "A2": read("C").startswith("源でない"),
            "A3": read("Z").startswith("源（") or read("K").startswith("源（"), "A4": read("LI").startswith("源でない")}
    for k, v in hits.items():
        print(k, "当たり" if v else "外れ")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
