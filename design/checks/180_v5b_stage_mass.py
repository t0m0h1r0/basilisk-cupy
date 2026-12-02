"""design/180（6 本目、V-5b）の追加の確かめ 4：二相・粘度比 55 の軽い相の内部の Δt 型は、修正の段の粘度の時刻だけを替えても
消えなかった（`180_v5b_stage_time.py` の R3）。**修正の段の質量の時刻**（C のノート159 の 2.4 節の (ii)）も合わせて替えると消えるかの、
切り分けの確かめ。**直しの設計ではない**（原因の確かめ）。**予測・読みは、流す前に、このコミットに固定して push する。**

式  いまの S1 の修正の段（加速度の形）：(M² − γτL)U₁ = M²(uⁿ + γτa)、a = (u⋆ − uⁿ)/τ。段の時刻 t_γ = tⁿ + γτ の運動量の式
    M_γ u_γ = M⁰uⁿ − γΔF + γτ L u と比べると、左辺の質量が M²、右辺が (1 − γ)M²uⁿ + γM⁰uⁿ − γΔF で、質量が変わる制御体積で
    (1 − γ)(M² − M⁰)(u_γ − uⁿ) だけ食い違う（D の式。この確かめの動機）。
変種（質量 m・粘性の行列 L の、修正の段での時刻）
   (end, end)      いまの S1（`180_v5b_time_form.py` と同じ値になること）
   (end, stage)    `180_v5b_stage_time.py` の stage（同じ値になること）
   (stage, end)    運動量の形の段：M_γ U₁ − γτ L² U₁ = M⁰uⁿ + γ(M²u⋆ − M⁰uⁿ)、M_γ = (1 − γ)M⁰ + γM²。
                   M² U₂ − γτ L² U₂ = M²u⋆ + (1 − γ)τ L² U₁
   (stage, stage)  上と同じで、第 1 段の L を t_γ の配置の物に（第 2 段は輸送の後の配置）
行    (密度比, 粘度比) = (1e3, 55)・(1e3, 1)・(1, 55)。形は P1b（KA は記録）。決まりは (S3) と同じ。
予測と読み（固定）
  (U0) 道具：(stage, ·) の変種が、一様な w = 1 を保ち（1e-10）、総運動量を保つ（相対 1e-11。密度比 1e3・粘度比 55、N = 64、64 ステップ）。
       密度比 1 では (stage, L) と (end, L) が同じ値（1e-11：質量が一様）。
  (U1) (1e3, 55)・(stage, stage)：P1b の軽い相の内部が (0) か (a)（弱い〜中）。
       当たり → 「二相（粘度比 55）の軽い相の内部の Δt 型は、修正の段の質量と粘度の時刻から来る（この模型）」。
       (b) のまま → 「段の質量・粘度の時刻では消えない」。それ以外 → 書かない。
  (U2) (1e3, 55)・(stage, end)：予測しない（記録：質量の時刻だけの効果）。
  (U3) (1e3, 1)・(stage, ·)：P1b の 3 つの領域が (0) か (a) のまま（中：もとが (a)）。外れ → 「段の質量の時刻を替えると、密度の跳びだけの行が悪くなる」。
  記録：帯の語、KA の語、Δt の係数の大きさ a（N = 256）。
実行：python design/checks/180_v5b_stage_mass.py [--workers 12]   （30 秒ほど）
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
CASES = ((1e3, 55.0), (1e3, 1.0), (1.0, 55.0))
LMODES, FORMS = (("end", "end"), ("end", "stage"), ("stage", "end"), ("stage", "stage")), ("P1b", "KA")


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
    mmode, lm = lmode
    L2 = G2["L"]
    L1 = L2 if lm == "end" else V.setup(n, ratio, C, a + V.GAM * C * h, b + V.GAM * C * h, *props)["L"]
    g = V.GAM
    if mmode == "end":
        acc = (us - u) / tau
        U1 = np.linalg.solve(np.diag(m2) - g * tau * L1, m2 * (u + g * tau * acc))
        k1 = (U1 - u) / (g * tau)
        return np.linalg.solve(np.diag(m2) - g * tau * L2, m2 * (u + (1.0 - g) * tau * k1 + g * tau * acc)), m2
    mg = (1.0 - g) * m0 + g * m2
    U1 = np.linalg.solve(np.diag(mg) - g * tau * L1, m0 * u + g * (m2 * us - m0 * u))
    return np.linalg.solve(np.diag(m2) - g * tau * L2, m2 * us + (1.0 - g) * tau * (L1 @ U1)), m2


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
            u, _ = step(u, n, ratio, C, a, b, props, form, lmode)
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


def tools():
    n, ratio, props, C = 64, 1e3, (MUH, MUH / 55.0), 0.25
    h = 1.0 / n
    out = {}
    for mm in (("stage", "end"), ("stage", "stage")):
        a, b = V.A0, V.B0
        u = np.ones(n)
        w = V.HM.dual_average(lambda x: V.shape(x, a, V.mode(ratio, *props)), n, ratio, a, b)
        p0 = float((V.setup(n, ratio, C, a, b, *props)["mm"] * w).sum())
        for _ in range(64):
            u, _ = step(u, n, ratio, C, a, b, props, "P1b", mm)
            w, m = step(w, n, ratio, C, a, b, props, "P1b", mm)
            a, b = a + C * h, b + C * h
        out[mm] = (float(np.abs(u - 1.0).max()), abs(float((m * w).sum()) - p0) / float((m * np.abs(w)).sum()))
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
                print("密度比 %g 粘度比 %g %-4s m:%-5s L:%-5s " % (r, v, f, *lm) + "  ".join(
                    "%s：%s〔%s〕 a = %.3e" % (reg, *t[reg]) for reg in REG), flush=True)
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")      # noqa: E731
    tl = tools()
    same = max(float(np.abs(res[(1.0, 55.0, n, k, f, ("stage", lm))]["u"] - res[(1.0, 55.0, n, k, f, ("end", lm))]["u"]).max())
               for n in (128, 256) for k in range(4) for f in FORMS for lm in ("end", "stage"))
    u0 = all(v[0] <= 1e-10 and v[1] <= 1e-11 for v in tl.values()) and same <= 1e-11
    print("(U0)", "当たり" if u0 else "外れ", "一様な w のずれ・運動量の変化：", {k: "%.1e %.1e" % v for k, v in tl.items()},
          "密度比 1 での差 %.1e" % same)
    w1 = tab[(1e3, 55.0, "P1b", ("stage", "stage"))]["軽い相の内部"][0]
    print("(U1)", "当たり" if good(w1) else "外れ", w1, "→",
          "二相（粘度比 55）の軽い相の内部の Δt 型は、修正の段の質量と粘度の時刻から来る（この模型）" if good(w1)
          else "段の質量・粘度の時刻では消えない" if w1.startswith("(b)") else "書かない")
    print("(U2) 記録", tab[(1e3, 55.0, "P1b", ("stage", "end"))]["軽い相の内部"][0])
    u3 = all(good(tab[(1e3, 1.0, "P1b", ("stage", lm))][reg][0]) for lm in ("end", "stage") for reg in REG)
    print("(U3)", "当たり" if u3 else "外れ：段の質量の時刻を替えると、密度の跳びだけの行が悪くなる")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
