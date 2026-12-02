"""design/180（6 本目、V-5b）の追加の確かめ 3：粘度の跳びがある時に残る Δt 型（`180_v5b_light_phase.py`・`180_v5b_viscosity_jump.py`）が、
修正の段の粘度の時刻（C のノート159 の条件 4：S1 は、修正の 2 つの段の両方で、輸送の後の配置の質量と粘度を使う）から来るかの、
切り分けの確かめ。**直しの設計ではない**（原因の確かめ。試作での作り方・質量との整合は、この確かめの外）。
**予測・読みは、流す前に、このコミットに固定して push する。**

変えるもの  修正の段（C1・C2）の粘性の行列 L の配置だけ。質量は、どの変種でも輸送の後の物（m²）のまま。予測の段・輸送は変えない。
   end    両方の段で、輸送の後の配置（いまの S1。`180_v5b_time_form.py` と同じ値になること）
   stage  C1 は時刻 tⁿ + γτ の配置、C2 は tⁿ + τ の配置
   mid    両方の段で、中点（tⁿ + τ/2）の配置
行    (密度比, 粘度比) = (1, 55)・(1e3, 55)・(1e3, 1)。形は P1b（KA は記録）。決まりは (S3) と同じ（T = 0.25、Δt₀ = T/128 から 4 本、
      N = 128・256、領域 3 つ、最大のノルム〔L2〕）。
予測と読み（固定）
  (R0) end の行は、`180_v5b_light_phase.py` の L1・L0・L4 の P1b と同じ語・同じ s（道具）。
  (R1) (1, 55)・stage：P1b の重い相の内部が (0) か (a)（中：ノート159 の 2.3 節の模型）。
       当たり → 「粘度の跳びだけの時の、重い相の内部の Δt 型は、修正の段の粘度の時刻から来る（この模型）」。
       (b) のまま → 「粘度の時刻ではない」。それ以外 → 書かない。
  (R2) (1, 55)・mid：同じく (0) か (a)（弱い〜中）。
  (R3) (1e3, 55)・stage：P1b の軽い相の内部が (0) か (a)（弱い：質量の時刻も効きうる〔ノート159 の 2.4 節〕）。
       当たり → 「二相（粘度比 55）の軽い相の内部の Δt 型も、粘度の時刻を段の時刻にすると消える（この模型）」。
       (b) のまま → 「粘度の時刻だけでは消えない」。それ以外 → 書かない。
  (R4) (1e3, 1)：粘度が一様なので、3 つの変種は同じ値（差 1e-12 以下。道具）。
  記録：帯の語、KA の語、Δt の係数の大きさ a（N = 256）。
実行：python design/checks/180_v5b_stage_time.py [--workers 12]   （30 秒ほど）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

import numpy as np             # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T, MUH = 0.25, 2e-3
REG = ("重い相の内部", "軽い相の内部", "帯")
CASES = ((1.0, 55.0), (1e3, 55.0), (1e3, 1.0))
LMODES, FORMS = ("end", "stage", "mid"), ("P1b", "KA")


def step(u, n, ratio, C, a, b, props, form, lmode):
    """V.s1_step for the forms KA and P1b, with the configuration of the corrector's viscous matrix chosen by lmode."""
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, ratio, C, a, b, *props), V.setup(n, ratio, C, a + C * h, b + C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    AP = V.rate(u, G0, "KA")
    P0 = np.diag(m0) - 0.5 * tau * G0["L"]
    if form == "KA":
        us = V.transport(u, G0, m2, C, "KA")
    else:
        ut = np.linalg.solve(P0, m0 * u)
        F = G0["out"] * V.carried(ut, G0, C, "KA")
        us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    acc = (us - u) / tau
    if lmode == "end":
        L1 = L2 = G2["L"]
    elif lmode == "mid":
        L1 = L2 = V.setup(n, ratio, C, a + 0.5 * C * h, b + 0.5 * C * h, *props)["L"]
    else:
        L1 = V.setup(n, ratio, C, a + V.GAM * C * h, b + V.GAM * C * h, *props)["L"]
        L2 = G2["L"]
    U1 = np.linalg.solve(np.diag(m2) - V.GAM * tau * L1, m2 * (u + V.GAM * tau * acc))
    k1 = (U1 - u) / (V.GAM * tau)
    return np.linalg.solve(np.diag(m2) - V.GAM * tau * L2, m2 * (u + (1.0 - V.GAM) * tau * k1 + V.GAM * tau * acc))


def job(args):
    ratio, vr, n, k, form, lmode = args
    steps = 128 * 2 ** k
    C = T * n / steps
    h = 1.0 / n
    props = (MUH, MUH / vr)
    a, b = V.A0, V.B0
    u = V.HM.dual_average(lambda x: V.shape(x, a, V.mode(ratio, *props)), n, ratio, a, b)
    ok = True
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            u = step(u, n, ratio, C, a, b, props, form, lmode)
            if not np.isfinite(u).all():
                ok = False
                break
            a, b = a + C * h, b + C * h
    return args, dict(u=u, ok=ok, a=a, b=b)


def row(res, ratio, vr, form, lmode):
    fields = {n: [res[(ratio, vr, n, k, form, lmode)] for k in range(4)] for n in (128, 256)}
    if not all(r["ok"] for n in fields for r in fields[n]):
        return {reg: ("（非有限）", "（非有限）", float("nan")) for reg in REG}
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
                a = c["info"][1]["a"]
        out[reg] = (w[0], w[1], a)
    return out


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(r, v, n, k, f, lm) for (r, v) in CASES for n in (128, 256) for k in range(4) for f in FORMS for lm in LMODES]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=2))
    tab = {}
    for (r, v) in CASES:
        for f in FORMS:
            for lm in LMODES:
                t = tab[(r, v, f, lm)] = row(res, r, v, f, lm)
                print("密度比 %g 粘度比 %g %-4s %-5s " % (r, v, f, lm) + "  ".join(
                    "%s：%s〔%s〕 a = %.3e" % (reg, *t[reg]) for reg in REG), flush=True)
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")      # noqa: E731

    def read(w, yes, no):
        return yes if good(w) else no if w.startswith("(b)") else "書かない（%s）" % w
    same = max(float(np.abs(res[(1e3, 1.0, n, k, f, lm)]["u"] - res[(1e3, 1.0, n, k, f, "end")]["u"]).max())
               for n in (128, 256) for k in range(4) for f in FORMS for lm in ("stage", "mid"))
    w1, w2, w3 = (tab[(1.0, 55.0, "P1b", "stage")]["重い相の内部"][0], tab[(1.0, 55.0, "P1b", "mid")]["重い相の内部"][0],
                  tab[(1e3, 55.0, "P1b", "stage")]["軽い相の内部"][0])
    print("(R1)", "当たり" if good(w1) else "外れ", w1, "→", read(
        w1, "粘度の跳びだけの時の、重い相の内部の Δt 型は、修正の段の粘度の時刻から来る（この模型）", "粘度の時刻ではない"))
    print("(R2)", "当たり" if good(w2) else "外れ", w2)
    print("(R3)", "当たり" if good(w3) else "外れ", w3, "→", read(
        w3, "二相（粘度比 55）の軽い相の内部の Δt 型も、粘度の時刻を段の時刻にすると消える（この模型）", "粘度の時刻だけでは消えない"))
    print("(R4)", "当たり" if same <= 1e-12 else "外れ", "粘度一様で 3 つの変種の差の最大 %.1e" % same)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
