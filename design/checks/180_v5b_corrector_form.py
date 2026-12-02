"""design/180（V-5b）：帰属の確かめ（`180_v5b_lte_attribution.py`）で、輸送の u⋆ の誤差を引いても軽い相の内部は (b) のまま、
輸送が厳密でも残る分（修正の段の側）が係数の大半だった。段の質量・粘度の時刻（`180_v5b_stage_mass.py`）でも消えない。
残る候補：**修正の段が、uⁿ に輸送の増分を一定の加速度として足す形であること**。段の途中の状態 uⁿ + γ(u⋆ − uⁿ) は、折れが古い位置に
ある場と新しい位置にある場の混合で、段の粘性の行列（折れ = 粘度の跳びは新しい位置）と合わない（D の読み。未確認）。
その切り分け。**直しの設計ではない**（下の lie の形は、一様な並進でだけ分割の誤差が無い：一般の流れでは 1 次）。
**予測・読みは、流す前に、このコミットに固定して push する。**

変種
   s1    いまの S1 + P1b（`180_v5b_time_form.py` と同じ値になること）
   lie   輸送を先に済ませ（K-A、運ぶ値は uⁿ から）、**輸送の後の状態 u⋆ から**、粘性だけの SDIRK2 を 1 ステップ：
         (M² − γτL²)U₁ = M²u⋆、(M² − γτL²)U₂ = M²u⋆ + (1 − γ)τ L² U₁。半ステップ（ũ）は使わない。
         この模型（一様な並進）では、連続の式で、並進と（動く座標での）拡散は交換するので、分割の誤差は無い。
行    (密度比, 粘度比) = (1e3, 55)・(1, 55)・(1e3, 1)。決まりは (S3) と同じ。
予測と読み（固定）
  (W0) 道具：lie が一様な w = 1 を保ち（1e-10）、総運動量を保つ（相対 1e-11）。s1 の行が、既にある値と同じ。
  (W1) (1e3, 55)・lie：軽い相の内部が (0) か (a)（中）。
       当たり → 「軽い相の内部の Δt 型は、修正の段が輸送の増分を一定の加速度として足す形から来る（この模型）」。
       (b) のまま → 「修正の段の加速度の形ではない」。それ以外 → 書かない。
  (W2) (1, 55)・lie：重い相の内部が (0) か (a)（中）。読みは (W1) と同じ形（粘度の跳びだけの場合）。
  (W3) (1e3, 1)・lie：3 つの領域が (0) か (a)（中）。
  記録：帯の語、Δt の係数の大きさ a（N = 256）、厳密解との差（N = 256、Δt = T/1024）。
実行：python design/checks/180_v5b_corrector_form.py [--workers 12]   （30 秒ほど）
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
CASES = ((1e3, 55.0), (1.0, 55.0), (1e3, 1.0))
LMODES, FORMS = ("s1", "lie"), ("P1b",)


def step(u, n, ratio, C, a, b, props, form, lmode):
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, ratio, C, a, b, *props), V.setup(n, ratio, C, a + C * h, b + C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    g = V.GAM
    P2 = np.diag(m2) - g * tau * G2["L"]
    if lmode == "lie":
        us = V.transport(u, G0, m2, C, "KA")
        U1 = np.linalg.solve(P2, m2 * us)
        return np.linalg.solve(P2, m2 * us + (1.0 - g) * tau * (G2["L"] @ U1))
    ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * G0["L"], m0 * u)
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    acc = (us - u) / tau
    U1 = np.linalg.solve(P2, m2 * (u + g * tau * acc))
    k1 = (U1 - u) / (g * tau)
    return np.linalg.solve(P2, m2 * (u + (1.0 - g) * tau * k1 + g * tau * acc))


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
    md = V.mode(ratio, *props)
    exa = V.HM.dual_average(lambda x: V.shape(x, a, md), n, ratio, a, b) * np.exp(-md[0] * T)
    return args, dict(u=u, ok=ok, a=a, b=b, err=float(np.abs(u - exa).max()) if ok else float("nan"))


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
    n, C, props = 64, 0.25, (MUH, MUH / 55.0)
    h = 1.0 / n
    a, b = V.A0, V.B0
    u = np.ones(n)
    w = V.HM.dual_average(lambda x: V.shape(x, a, V.mode(1e3, *props)), n, 1e3, a, b)
    p0 = float((V.setup(n, 1e3, C, a, b, *props)["mm"] * w).sum())
    for _ in range(64):
        u = step(u, n, 1e3, C, a, b, props, "P1b", "lie")
        w = step(w, n, 1e3, C, a, b, props, "P1b", "lie")
        a, b = a + C * h, b + C * h
    m = V.setup(n, 1e3, C, a, b, *props)["mm"]
    return float(np.abs(u - 1.0).max()), abs(float((m * w).sum()) - p0) / float((m * np.abs(w)).sum())


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(r, v, n, k, f, lm) for (r, v) in CASES for n in (128, 256) for k in range(4) for f in FORMS for lm in LMODES]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=2))
    tab = {}
    for (r, v) in CASES:
        for lm in LMODES:
            t = tab[(r, v, lm)] = row(res, r, v, "P1b", lm)
            print("密度比 %g 粘度比 %g %-3s " % (r, v, lm) + "  ".join("%s：%s〔%s〕 a = %.3e" % (reg, *t[reg]) for reg in REG)
                  + "  厳密解との差（N = 256、T/1024）%.3e" % res[(r, v, 256, 3, "P1b", lm)]["err"], flush=True)
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")      # noqa: E731
    one, dp = tools()
    print("(W0)", "当たり" if (one <= 1e-10 and dp <= 1e-11) else "外れ", "一様な w のずれ %.1e、運動量の変化 %.1e" % (one, dp))

    def read(w, yes):
        return yes if good(w) else "修正の段の加速度の形ではない" if w.startswith("(b)") else "書かない（%s）" % w
    w1 = tab[(1e3, 55.0, "lie")]["軽い相の内部"][0]
    w2 = tab[(1.0, 55.0, "lie")]["重い相の内部"][0]
    print("(W1)", "当たり" if good(w1) else "外れ", w1, "→", read(
        w1, "軽い相の内部の Δt 型は、修正の段が輸送の増分を一定の加速度として足す形から来る（この模型）"))
    print("(W2)", "当たり" if good(w2) else "外れ", w2, "→", read(
        w2, "粘度の跳びだけの時の、重い相の内部の Δt 型は、修正の段の加速度の形から来る（この模型）"))
    w3 = all(good(tab[(1e3, 1.0, "lie")][reg][0]) for reg in REG)
    print("(W3)", "当たり" if w3 else "外れ")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
