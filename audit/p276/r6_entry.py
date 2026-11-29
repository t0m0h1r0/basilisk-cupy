"""R6 の評価の入口の本（cases.r0_parts.static_drop、厳密な曲率、PR #235 の枝の "r0"・"conserving-base"・"basilisk"）で、
design/264 の n0（最初の 1/8 区間の max|u|）を測る。 PYTHONPATH=<PR #235 の木> python r6_entry.py"""
import multiprocessing as mp
import os


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    warnings.filterwarnings("ignore")
    import numpy as np

    from basilisk_cupy.time.basilisk_centered import CenteredNS
    import cases.r0_eval as E
    import cases.r0_parts as P

    name, n, off = a
    hist = []
    orig = CenteredNS.step

    def step(self, *x, **k):
        orig(self, *x, **k)
        u, v = np.asarray(self.u[0].interior), np.asarray(self.u[1].interior)
        hist.append((float(self.clock.t), float(np.hypot(u, v).max())))

    CenteredNS.step = step
    conf = dict(E.DEFAULTS, **E.CONFIGS[name], name=name)
    P.static_drop(n=n, curvature="exact", offset=off, conf=conf)
    m = [max([h[1] for h in hist if k / 8 < h[0] <= (k + 1) / 8 + 1e-9] or [0.0]) for k in range(8)]
    return "%-16s N%-3d off %-10s m_k(max|u|) %s" % (name, n, off, " ".join("%.1e" % x for x in m))


if __name__ == "__main__":
    J = [(c, n, o) for c in ("r0", "conserving-base", "basilisk") for n in (32, 64) for o in ((0.0, 0.0), (0.3, 0.2))]
    with mp.get_context("spawn").Pool(6) as p:
        for line in p.map(job, J):
            print(line, flush=True)
