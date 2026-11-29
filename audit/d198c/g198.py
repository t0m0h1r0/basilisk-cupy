"""監修：8.8 節の (vii) の読み（全時刻で x の一様性と f の変化 <= 1e-6、g = max m_k/m_j <= 1.5、床なし）を、伸びないはずの
(a) の本（Pi = 0.3、位置 0.001・0.01、密度比 100・1000、種 1e-12、t = 8）に当てる。 PYTHONPATH=<main> python g198.py"""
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
    ratio, off = a
    r = poiseuille(mod="a", ratio=ratio, dtn=0.098, offset=off, seed=1e-12, t_end=8.0, n=32)
    m = [max([d for t, d in hist if i < t <= i + 1] or [0.0]) for i in range(8)]
    g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8) if m[j] > 0)
    return {"ratio": ratio, "offset": off, "blew": r["blew"], "m": [float("%.3g" % x) for x in m], "g": g,
            "f_change": r["f_change"]}


if __name__ == "__main__":
    J = [(1000.0, 0.001), (1000.0, 0.01), (100.0, 0.0), (1000.0, 0.0)]
    with mp.get_context("spawn").Pool(4) as p:
        for r in p.imap_unordered(job, J):
            print(json.dumps(r), flush=True)
