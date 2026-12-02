"""design/180（V-5b）：粘度の跳びがある二相の、軽い相の内部の Δt 型への、直しの形 1 つの確かめ（F の依頼 2026-12-02、行 G2）。

分かっていること（`180_v5b_position_sampling.py` の (P)：先に固定、当たり）：lie の形で、粘性の 1 ステップを厳密な場に当てた誤差を引くと
軽い相の内部は (a) になり、輸送の誤差を引いても (b) のまま。源は輸送の運ぶ値ではなく、粘性の側にある。
**D の読み（この確かめの対象。未確認）**：状態は、制御体積の「質量で重みづけた平均」（`dual_average`）だが、粘性の作用素は、それを
制御体積の中心の点の値として扱い、面の抵抗を h/μ（切られたセルは調和平均）にしている。折れのある場では、平均と点の値が O(h) 違い、
その差は界面の位置で変わる。
**直しの形 V-Ψ**：流束 q = μ w_x が局所で一定なら w(x) = w(x₀) + q Ψ(x)、Ψ(x) = ∫^x dξ/μ（抵抗の座標）。質量で重みづけた平均は
ū_d = w(x₀) + q <Ψ>_d。よって、隣り合う制御体積の間の抵抗を **R = <Ψ>_d − <Ψ>_{d−1}**（Ψ の、質量で重みづけた平均の差）にする：
q = (ū_d − ū_{d−1}) / R。流束の形（保存）、対称、R > 0（Ψ は単調）。密度・粘度が一様なら R = h/μ（いまの形と同じ）。
輸送・時間の形（S1 + P1b）は変えない。**予測・読みは、流す前に、このコミットに固定して push する。**

行    (密度比, 粘度比) = (1e3, 55)・(1, 55)・(1e3, 1)。S1 + P1b。作用素：old（いまの形）・psi（V-Ψ）。決まりは (S3) と同じ。
予測と読み（固定）
  (F0) 道具：psi の L は対称（1e-12）・行の和 0（1e-9 × 最大の成分）・非対角は正。密度比 1・粘度一様で old と同じ（相対 1e-10）。
       psi で、一様な w = 1 を保ち（1e-10）、総運動量を保つ（1e-11）。old の行は、既にある値と同じ。
  (F1) (1e3, 55)・psi：軽い相の内部が (0) か (a)（弱い〜中）。
       当たり →「軽い相の内部の Δt 型は、粘性の作用素が、切られた制御体積の平均を点の値として扱うことから来る（この模型）。
       抵抗を Ψ の平均の差にすると消える」。(b) のまま →「この直しでは消えない」。それ以外 → 書かない。
  (F2) (1, 55)・psi：重い相の内部が (0) か (a)（弱い〜中）。読みは (F1) と同じ形。
  (F3) (1e3, 1)・psi：3 つの領域が (0) か (a) のまま（中）。
  (F4) 厳密解との差（N = 256、Δt = T/1024、領域ごとの最大）：psi が、3 つの場合・3 つの領域の全てで old の 1.2 倍以下（弱い）。
  (F5) 安定：`180_v5b_time_form.py` の (S4) の 24 条件（N = 64、T = 1、密度比 1e3〜1e6 × C 3 通り × 物性 2 通り）を、psi + P1b が全て通る
       （中。通る = 同じ決まり：max|w| が max(初め, donor の値) の 1.05 倍以内、エネルギーが 1.01 倍以内。donor の値は old の作用素の物）。
  記録：Δt の係数の大きさ a（N = 256）、厳密解との差の次数（C = 0.25、N = 128 → 256）。
実行：python design/checks/180_v5b_viscous_resistance.py [--workers 12]   （1〜2 分）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import itertools               # noqa: E402
import math                    # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

import numpy as np             # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T, MUH = 0.25, 2e-3
REG = ("重い相の内部", "軽い相の内部", "帯")
CASES = ((1e3, 55.0), (1.0, 55.0), (1e3, 1.0))
_old_setup = V.setup


def psi_L(n, ratio, a, b, muH, muL):
    """The viscous matrix with the resistance R = <Psi>_d - <Psi>_{d-1} (mass-weighted averages over the dual CVs)."""
    h = 1.0 / n
    a0, w = a % 1.0, b - a
    ks = np.array([-1.0, 0.0, 1.0, 2.0])

    def heavy_len(x):                                          # length of the heavy phase in [0, x), x >= 0
        x = np.asarray(x, float)[..., None]
        return (np.clip(x - a0 - ks, 0.0, w) - np.clip(-a0 - ks, 0.0, w)).sum(-1)

    def psi(x):
        return np.asarray(x, float) / muL + (1.0 / muH - 1.0 / muL) * heavy_len(x)
    lo = np.arange(n + 1) * h
    hi = lo + h
    br = np.concatenate([a0 + ks, a0 + w + ks])                 # phase changes
    pts = np.sort(np.concatenate([lo[:, None], np.clip(br[None, :], lo[:, None], hi[:, None]), hi[:, None]], axis=1), axis=1)
    mid, ln = 0.5 * (pts[:, 1:] + pts[:, :-1]), pts[:, 1:] - pts[:, :-1]
    rho = np.where(np.mod(mid - a0, 1.0) < w, 1.0, 1.0 / ratio)
    m = (rho * ln).sum(1)
    P = (rho * ln * psi(mid)).sum(1)                            # exact: rho constant and Psi linear on each piece
    avg = (P[:-1] + P[1:]) / (m[:-1] + m[1:])                   # <Psi>_d, d = 0..n-1 (cells d and d + 1)
    R = np.empty(n)
    R[1:] = avg[1:] - avg[:-1]                                  # between the dual CVs d - 1 and d
    R[0] = avg[0] + float(psi(1.0)) - avg[-1]
    g = 1.0 / R
    d = np.arange(n)
    L = np.zeros((n, n))
    L[d, d] = -(g[(d + 1) % n] + g[d])
    L[d, (d + 1) % n] += g[(d + 1) % n]
    L[d, (d - 1) % n] += g[d]
    return L


def _psi_setup(n, ratio, C, a, b, muH, muL):
    G = _old_setup(n, ratio, C, a, b, muH, muL)
    G["L"] = psi_L(n, ratio, a, b, muH, muL)
    return G


def _run(args, op):
    V.setup = _psi_setup if op == "psi" else _old_setup
    try:
        return V.run(args)[1]
    finally:
        V.setup = _old_setup


def job(args):
    ratio, vr, n, k, op = args
    steps = 128 * 2 ** k
    props = (MUH, MUH / vr)
    r = _run((n, ratio, T * n / steps, steps, props, "P1b", "mode"), op)
    md = V.mode(ratio, *props)
    ex = V.HM.dual_average(lambda x: V.shape(x, r["a"], md), n, ratio, r["a"], r["b"]) * math.exp(-md[0] * T)
    reg = V.regions(n, r["a"], r["b"])
    r["err"] = {q: float(np.abs(r["u"] - ex)[reg[q]].max()) for q in REG}
    return args, r


def sjob(args):
    ratio, C, props, form, op = args
    return args, _run((64, ratio, C, int(round(64 / C)), props, form, "mode3"), op)


def classify(fields):
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        c = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind="max")
        out[reg] = (c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else ""), c["info"][1]["a"])
    return out


def tools():
    n = 64
    Lp, Lo = psi_L(n, 1e3, V.A0 + 0.37 / n, V.B0 + 0.37 / n, MUH, MUH / 55.0), None
    sym = float(np.abs(Lp - Lp.T).max() / np.abs(Lp).max())
    rows = float(np.abs(Lp.sum(1)).max() / np.abs(Lp).max())
    off = bool((Lp - np.diag(np.diag(Lp)) >= 0).all())
    Lo = _old_setup(n, 1.0, 0.25, V.A0, V.B0, MUH, MUH)["L"]
    same = float(np.abs(psi_L(n, 1.0, V.A0, V.B0, MUH, MUH) - Lo).max() / np.abs(Lo).max())
    one = _run((n, 1e3, 0.25, 64, (MUH, MUH / 55.0), "P1b", "one"), "psi")
    mom = _run((n, 1e3, 0.25, 64, (MUH, MUH / 55.0), "P1b", "mode"), "psi")
    return sym, rows, off, same, float(np.abs(one["u"] - 1.0).max()), mom["dp"]


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    Y5, WEAK = (2e-3, 2e-3 / 55.0), (1e-5, 1e-5 / 55.0)
    jobs = [(r, v, n, k, op) for (r, v) in CASES for n in (128, 256) for k in range(4) for op in ("old", "psi")]
    sj = [(r, C, p, f, op) for r, C, p in itertools.product((1e3, 1e4, 1e5, 1e6), (0.125, 0.25, 0.5), (Y5, WEAK))
          for f, op in (("donor", "old"), ("P1b", "psi"))]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=1))
        sres = dict(ex.map(sjob, sj, chunksize=2))
    sym, rows, off, same, one, dp = tools()
    f0 = sym <= 1e-12 and rows <= 1e-9 and off and same <= 1e-10 and one <= 1e-10 and dp <= 1e-11
    print("(F0) %s  対称 %.1e、行の和 %.1e、非対角が正 %s、一様で old との差 %.1e、一様な w のずれ %.1e、運動量 %.1e" % (
        "当たり" if f0 else "外れ", sym, rows, off, same, one, dp), flush=True)
    tab = {}
    for (r, v) in CASES:
        for op in ("old", "psi"):
            t = tab[(r, v, op)] = classify({n: [res[(r, v, n, k, op)] for k in range(4)] for n in (128, 256)})
            e1, e2 = res[(r, v, 128, 0, op)]["err"], res[(r, v, 256, 1, op)]["err"]
            ef = res[(r, v, 256, 3, op)]["err"]
            print("密度比 %g 粘度比 %g %-3s " % (r, v, op) + "  ".join(
                "%s：%s a = %.3e 差 %.3e（次数 %.2f）" % (reg, t[reg][0], t[reg][1], ef[reg], math.log2(e1[reg] / e2[reg])) for reg in REG), flush=True)
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")      # noqa: E731

    def read(w):
        return "抵抗を Ψ の平均の差にすると消える" if good(w) else "この直しでは消えない" if w.startswith("(b)") else "書かない（%s）" % w
    w1, w2 = tab[(1e3, 55.0, "psi")]["軽い相の内部"][0], tab[(1.0, 55.0, "psi")]["重い相の内部"][0]
    print("(F1)", "当たり" if good(w1) else "外れ", w1, "→", read(w1))
    print("(F2)", "当たり" if good(w2) else "外れ", w2, "→", read(w2))
    f3 = all(good(tab[(1e3, 1.0, "psi")][reg][0]) for reg in REG)
    print("(F3)", "当たり" if f3 else "外れ")
    worst = max(res[(r, v, 256, 3, "psi")]["err"][reg] / res[(r, v, 256, 3, "old")]["err"][reg] for (r, v) in CASES for reg in REG)
    print("(F4)", "当たり" if worst <= 1.2 else "外れ", "psi／old の厳密解との差の比の最大 %.2f" % worst)
    npass, fails = 0, []
    for r, C, p in itertools.product((1e3, 1e4, 1e5, 1e6), (0.125, 0.25, 0.5), (Y5, WEAK)):
        d, x = sres[(r, C, p, "donor", "old")], sres[(r, C, p, "P1b", "psi")]
        okk = x["ok"] and x["wmax"] <= 1.05 * max(1.0, d["wmax"]) and x["emax"] <= 1.01
        npass += okk
        if not okk:
            fails.append("r=%g,C=%g,%s：max %.3g、E %.3g" % (r, C, "Y5" if p == Y5 else "弱", x["wmax"], x["emax"]))
    print("(F5)", "当たり" if npass == 24 else "外れ", "%d / 24" % npass, "；".join(fails[:6]))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
