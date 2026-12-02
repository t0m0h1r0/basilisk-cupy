"""design/180（6 本目、V-5b）の追加の確かめ 2：`180_v5b_light_phase.py` の (L) の表で、密度の跳びだけ（L4）では P1b が全ての領域で
(a)、粘度の跳びだけ（L1）では重い相の内部が (b) だった（記録）。Δt に比例する誤差が、粘度の跳びの大きさとともにどう変わるかを見る。
新しい形・直しは足さない。**予測・読みは、流す前に、このコミットに固定して push する。**

行    密度比 {1e3, 1} × 粘度比 {1, 2, 10, 55}（μ_H = 2e-3。初めの値は、その物性の固有モード）。形は P1b（KA は記録）。
      決まりは `180_v5b_time_form.py` の (S3) と同じ（T = 0.25、Δt₀ = T/128 から 4 本、N = 128・256、領域 3 つ、最大のノルム）。
記録  型の語と、Δt の係数の大きさ a（`319_dt_coefficient.grid_word` の info["a"]、N = 256、最大のノルム）。
予測（中：(L) の表から）と読み（固定）
  密度比ごとに、次の 2 つが両方成り立つ時だけ、「この模型で、P1b の Δt に比例する誤差は、粘度の跳びとともに現れ、跳びとともに
  大きくなる」と書く：
   (J1) 粘度比 1 の行の、重い相の内部と軽い相の内部が、(0) か (a)。
   (J2) a（N = 256）が、重い相の内部・軽い相の内部の両方で、粘度比 2 < 10 < 55 の順に大きい。
  どちらかが成り立たない密度比では、この文を書かない（成り立たなかった項目を書く）。機構（なぜ粘度の跳びで出るか）は、この確かめからは書かない。
  予測：両方の密度比で成り立つ。
実行：python design/checks/180_v5b_viscosity_jump.py [--workers 12]   （30 秒ほど）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T = 0.25
MUH = 2e-3
REG = ("重い相の内部", "軽い相の内部", "帯")
RATIOS, VISC, FORMS = (1e3, 1.0), (1.0, 2.0, 10.0, 55.0), ("P1b", "KA")


def job(args):
    ratio, vr, n, k, form = args
    steps = 128 * 2 ** k
    _, r = V.run((n, ratio, T * n / steps, steps, (MUH, MUH / vr), form, "mode"))
    return args, r


def row(res, ratio, vr, form):
    fields = {n: [res[(ratio, vr, n, k, form)] for k in range(4)] for n in (128, 256)}
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        c = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind="max")
        out[reg] = (c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else ""), c["info"][1]["a"])
    return out


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(r, v, n, k, f) for r in RATIOS for v in VISC for n in (128, 256) for k in range(4) for f in FORMS]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=2))
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")      # noqa: E731
    for ratio in RATIOS:
        tab = {(v, f): row(res, ratio, v, f) for v in VISC for f in FORMS}
        for f in FORMS:
            for v in VISC:
                print("密度比 %g 粘度比 %-3g %-4s " % (ratio, v, f) + "  ".join(
                    "%s：%s a = %.3e" % (reg, tab[(v, f)][reg][0], tab[(v, f)][reg][1]) for reg in REG), flush=True)
        j1 = all(good(tab[(1.0, "P1b")][reg][0]) for reg in REG[:2])
        j2 = all(tab[(2.0, "P1b")][reg][1] < tab[(10.0, "P1b")][reg][1] < tab[(55.0, "P1b")][reg][1] for reg in REG[:2])
        print("密度比 %g：(J1) %s (J2) %s → %s" % (ratio, "成り立つ" if j1 else "成り立たない", "成り立つ" if j2 else "成り立たない",
              "この模型で、P1b の Δt に比例する誤差は、粘度の跳びとともに現れ、跳びとともに大きくなる" if (j1 and j2) else "文を書かない"), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
