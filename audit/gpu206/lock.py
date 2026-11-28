"""監修 #206：液滴の渦（密度比 1000、表面張力）で、CPU と GPU の差の育ち方を、CPU どうしの丸めの摂動（初期の u に 1e-15）と並べる。
usage: PYTHONPATH=. python audit/gpu206/lock.py N cand"""
import sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "audit/gpu206")
from eq import build
from basilisk_cupy.backend import to_numpy

N, cand = int(sys.argv[1]), bool(int(sys.argv[2]))
runs = {}
for name, backend in (("cpu", "numpy"), ("gpu", "cupy"), ("cpu_pert", "numpy")):
    ns, tp, t_end, _ = build("vortex", N, backend, cand)
    if name == "cpu_pert":
        rng = np.random.default_rng(0)
        ns.u[0].interior = ns.u[0].interior + 1e-15 * rng.standard_normal((N, N))
        ns.start(events=[t_end])
    runs[name] = (ns, tp)


def state(name):
    ns, tp = runs[name]
    return np.stack([to_numpy(ns.u[0].interior), to_numpy(ns.u[1].interior), to_numpy(tp.f.interior)])


i = 0
while runs["cpu"][0].clock.t < t_end - 1e-12:
    for ns, _ in runs.values():
        ns.step()
    i += 1
    if i in (1, 2, 3, 5, 10, 20, 30, 40, 60, 80, 100, 120) or runs["cpu"][0].clock.t >= t_end - 1e-12:
        c, g, p = state("cpu"), state("gpu"), state("cpu_pert")
        it = lambda n: (runs[n][0].mgp.i, runs[n][0].mgpf.i, runs[n][0].mgu.i)
        print("step %4d t %.3f  CPU-GPU u %.1e f %.1e | CPU-CPU(1e-15) u %.1e f %.1e | |u|max %.2f  mg iters (p, pf, visc) CPU %s GPU %s"
              % (i, runs["cpu"][0].clock.t, np.abs(c[:2] - g[:2]).max(), np.abs(c[2] - g[2]).max(),
                 np.abs(c[:2] - p[:2]).max(), np.abs(c[2] - p[2]).max(), np.abs(c[:2]).max(), it("cpu"), it("gpu")), flush=True)
