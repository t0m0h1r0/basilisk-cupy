"""監修：8.8 節の (vii) の種 2 通りの読み（b62f530）の前提。(a)、Pi = 0.3、N = 32、t = 8 の本を、種 0・1e-12・1e-10・1e-8 で流し、
雑音の水準と種の応答を分ける。 PYTHONPATH=. python audit/d198s/seeds.py"""
import json
import multiprocessing as mp
import os


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_198 import poiseuille

    hist = []
    orig = CenteredNS.step

    def step(self, *x, **k):
        orig(self, *x, **k)
        u, v = np.asarray(self.u[0].interior), np.asarray(self.u[1].interior)
        hist.append((float(self.clock.t), max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))))

    CenteredNS.step = step
    ratio, off, seed = a
    r = poiseuille(mod="a", ratio=ratio, dtn=0.098, offset=off, seed=seed, t_end=8.0, n=32)
    m = [max([d for t, d in hist if i < t <= i + 1] or [0.0]) for i in range(8)]
    g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8) if m[j] > 0)
    return {"ratio": ratio, "offset": off, "seed": seed, "blew": r["blew"], "m": [float("%.3g" % x) for x in m], "g": g,
            "f_change": r["f_change"]}


if __name__ == "__main__":
    J = [(r, o, s) for r, o in ((100.0, 0.0), (1000.0, 0.01)) for s in (0.0, 1e-12, 1e-10, 1e-8)]
    with mp.get_context("spawn").Pool(8) as p:
        for r in p.imap_unordered(job, J):
            print(json.dumps(r), flush=True)
